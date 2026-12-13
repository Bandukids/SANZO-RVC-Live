package io.sanzo.rvclive;

import ai.onnxruntime.*;
import java.io.*;
import java.util.*;
import java.nio.*;

final class MobileVoice implements AutoCloseable {
    static final int BLOCK=48000, HOP=38400, LEFT=4800, FADE=960;
    private final OrtEnvironment env=OrtEnvironment.getEnvironment();
    private final OrtSession session;

    MobileVoice(File file) throws Exception {
        try(OrtSession.SessionOptions opt=new OrtSession.SessionOptions()){
            opt.setIntraOpNumThreads(Math.max(1, Math.min(4,Runtime.getRuntime().availableProcessors()/2)));
            opt.setInterOpNumThreads(1);
            opt.setCPUArenaAllocator(false);
            opt.setMemoryPatternOptimization(false);
            session=env.createSession(file.getAbsolutePath(),opt);
        }
        try {
            Map<String,NodeInfo> inputs=session.getInputInfo();
            verify(inputs.get("wave"),OnnxJavaType.FLOAT,16000);
            verify(inputs.get("pitch"),OnnxJavaType.INT64,100);
            verify(inputs.get("hz"),OnnxJavaType.FLOAT,100);
            if(inputs.size()!=3 || !session.getOutputNames().equals(Collections.singleton("voice")))
                throw new IOException("模型格式不兼容");
        } catch(Exception e) {session.close();throw e;}
    }
    private static void verify(NodeInfo node,OnnxJavaType type,int length) throws IOException {
        if(node==null || !(node.getInfo() instanceof TensorInfo))throw new IOException("模型缺少输入");
        TensorInfo ti=(TensorInfo)node.getInfo();
        if(ti.type!=type || !Arrays.equals(ti.getShape(),new long[]{1,length}))
            throw new IOException("模型维度不匹配");
    }
    private float[] run(short[] samples,int shift) throws Exception {
        float[] wave=AudioMath.downsample(samples);
        float[] hz=AudioMath.pitch(wave,shift);
        long[] bins=AudioMath.bins(hz);
        try(OnnxTensor x=OnnxTensor.createTensor(env,FloatBuffer.wrap(wave),new long[]{1,16000});
            OnnxTensor p=OnnxTensor.createTensor(env,LongBuffer.wrap(bins),new long[]{1,100});
            OnnxTensor f=OnnxTensor.createTensor(env,FloatBuffer.wrap(hz),new long[]{1,100})) {
            Map<String,OnnxTensor> args=new HashMap<>();
            args.put("wave",x);args.put("pitch",p);args.put("hz",f);
            try(OrtSession.Result r=session.run(args)){
                OnnxTensor y=(OnnxTensor)r.get(0);
                if(y.getInfo().type!=OnnxJavaType.FLOAT ||
                        !Arrays.equals(y.getInfo().getShape(),new long[]{1,BLOCK}))
                    throw new IOException("模型输出格式不支持");
                float[] output=new float[BLOCK];
                y.getFloatBuffer().get(output);
                for(float v:output)if(!Float.isFinite(v))throw new IOException("推理异常");
                return output;
            }
        }
    }
    void test() throws Exception {
        short[] tone=new short[BLOCK];
        for(int i=0;i<BLOCK;i++)tone[i]=(short)(5000*Math.sin(2*Math.PI*180*i/BLOCK));
        float[] y=run(tone,0);
        for(float sample:y)if(Math.abs(sample)>1e-6)return;
        throw new IOException("模型无输出");
    }

    // 100 ms of context on either side. Retain a 20 ms overlap for crossfading.
    short[] render(short[] context,float[] tail,int shift,double gain) throws Exception {
        int peak=0;
        for(short s:context)peak=Math.max(peak,Math.abs((int)s));
        float[] raw=peak<70?new float[BLOCK]:run(context,shift);
        short[] out=new short[HOP];
        for(int i=0;i<HOP;i++){
            float v=raw[LEFT+i];
            if(i<FADE) {
                float alpha=(float)i/FADE;
                v=v*alpha+tail[i]*(1-alpha);
            }
            out[i]=AudioMath.limit(v*32768*gain);
        }
        System.arraycopy(raw,LEFT+HOP,tail,0,FADE);
        return out;
    }
    @Override public void close() throws OrtException {session.close();}
}
