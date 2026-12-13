package io.sanzo.rvclive;

import java.io.*;
import java.nio.*;
import java.util.function.BooleanSupplier;

/** Bounded PCM import from a document provider, including non-seekable streams. */
final class WavInput {
    private static final int RIFF=0x52494646, WAVE=0x57415645, FMT=0x666d7420, DATA=0x64617461;
    private static final int MAX_HEADER=1024*1024;
    static final class FormatError extends IOException {
        FormatError(String reason) {super(reason);}
    }
    static short[] read(InputStream stream,BooleanSupplier cancelled) throws IOException {
        DataInputStream in=new DataInputStream(new BufferedInputStream(stream));
        if(in.readInt()!=RIFF)throw new FormatError("请选择 WAV 文件。");
        long left=Integer.toUnsignedLong(Integer.reverseBytes(in.readInt()))-4;
        if(in.readInt()!=WAVE)throw new FormatError("请选择 WAV 文件。");
        int rate=0,channels=0,remaining=MAX_HEADER;
        byte[] scratch=new byte[8192];
        while(left>=8 && remaining>=8) {
            if(cancelled.getAsBoolean())throw new InterruptedIOException();
            int id=in.readInt(), size=Integer.reverseBytes(in.readInt());
            left-=8;remaining-=8;
            if(size<0||size>left)throw new FormatError("WAV 文件长度异常。");
            if(id==DATA) {
                if(rate==0||size%(channels*2)!=0)throw new FormatError("WAV 音频数据不完整。");
                int frames=size/(channels*2);
                if(frames<rate/2||frames>rate*30)throw new FormatError("请选择 0.5 至 30 秒的 WAV 文件。");
                short[] mono=new short[frames];
                for(int i=0;i<frames;) {
                    if(cancelled.getAsBoolean())throw new InterruptedIOException();
                    int bytes=Math.min((frames-i)*channels*2,scratch.length);
                    in.readFully(scratch,0,bytes);
                    ShortBuffer samples=ByteBuffer.wrap(scratch,0,bytes).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer();
                    while(samples.hasRemaining()) {
                        short s=samples.get();
                        mono[i++]=channels==1?s:(short)((s+samples.get())/2);
                    }
                }
                return to48k(mono,rate);
            }
            if(size>remaining)break;
            int padded=size+(size&1);
            remaining-=padded;left-=padded;
            if(id==FMT) {
                if(size<16||rate!=0)throw new FormatError("WAV 格式块异常。");
                in.readFully(scratch,0,16);padded-=16;
                ByteBuffer fmt=ByteBuffer.wrap(scratch).order(ByteOrder.LITTLE_ENDIAN);
                int codec=fmt.getShort();
                channels=fmt.getShort();rate=fmt.getInt();
                if(codec!=1||(channels!=1&&channels!=2)||rate<8000||rate>48000||
                   fmt.getShort(12)!=channels*2||fmt.getShort(14)!=16)
                    throw new FormatError("支持 8–48 kHz、16 位 PCM、单声道或双声道 WAV。");
            }
            while(padded>0) {
                if(cancelled.getAsBoolean())throw new InterruptedIOException();
                int n=Math.min(padded,scratch.length);
                in.readFully(scratch,0,n);padded-=n;
            }
        }
        throw new FormatError("未找到可读取的 WAV 音频。");
    }
    private static short[] to48k(short[] x,int rate) {
        if(rate==AudioMath.RATE)return x;
        short[] y=new short[(int)Math.round(x.length*(double)AudioMath.RATE/rate)];
        for(int i=0;i<y.length;i++){
            double pos=(double)i*rate/AudioMath.RATE;
            int j=(int)pos;
            y[i]=(short)Math.round(x[j]+(x[Math.min(j+1,x.length-1)]-x[j])*(pos-j));
        }
        return y;
    }
}
