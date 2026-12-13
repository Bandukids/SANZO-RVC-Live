package io.sanzo.rvclive;

import android.Manifest;
import android.app.*;
import android.content.*;
import android.content.pm.PackageManager;
import android.graphics.Color;
import android.media.*;
import android.net.Uri;
import android.os.*;
import android.provider.OpenableColumns;
import android.view.*;
import android.webkit.*;
import android.widget.*;
import java.io.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.*;
import java.util.concurrent.*;
import org.json.*;

public final class MainActivity extends Activity {
    private static final int MIC=41, MODEL=42, SAVE=43, WAV=44, RATE=48000;
    private final ExecutorService audio=Executors.newSingleThreadExecutor();
    private WebView web;
    private AudioManager manager;
    private volatile boolean cancel,foreground,dead;
    private volatile String mode="idle",message="先录一段话，再切换音色试听。",modelName="";
    private volatile short[] dry,wet;
    private volatile int progress,peak;
    private File model;
    private MobileVoice engine;
    private String effect="bright";
    private int pitch=4,gain=90;
    private String pending="";
    private long lastUpdate;

    private final AudioDeviceCallback devices=new AudioDeviceCallback(){
        @Override public void onAudioDevicesRemoved(AudioDeviceInfo[] gone){
            if(mode.equals("monitor")||mode.equals("play"))cancel=true;
        }
    };
    @Override public void onCreate(Bundle state){
        super.onCreate(state);
        manager=(AudioManager)getSystemService(AUDIO_SERVICE);
        manager.registerAudioDeviceCallback(devices,new Handler(Looper.getMainLooper()));
        model=new File(getFilesDir(),"voice.onnx");
        if(model.isFile())modelName=getPreferences(0).getString("voice","本地音色");
        web=new WebView(this);
        web.setId(android.R.id.custom);
        FrameLayout frame=new FrameLayout(this);
        frame.setBackgroundColor(Color.rgb(8,14,25));
        frame.addView(web);
        frame.setOnApplyWindowInsetsListener((v,insets)->{
            v.setPadding(insets.getSystemWindowInsetLeft(),insets.getSystemWindowInsetTop(),
                         insets.getSystemWindowInsetRight(),insets.getSystemWindowInsetBottom());
            return insets.consumeSystemWindowInsets();
        });
        setContentView(frame);
        web.setBackgroundColor(Color.rgb(8,14,25));
        WebSettings settings=web.getSettings();
        settings.setJavaScriptEnabled(true);
        settings.setAllowFileAccess(false);
        settings.setAllowContentAccess(false);
        settings.setBlockNetworkLoads(true);
        web.setWebViewClient(new WebViewClient(){
            @Override public boolean shouldOverrideUrlLoading(WebView w,WebResourceRequest r){return true;}
            @Override public void onPageFinished(WebView w,String url){publish();}
        });
        web.addJavascriptInterface(new Control(),"Sanzo");
        try(InputStream stream=getAssets().open("mobile.html"); ByteArrayOutputStream page=new ByteArrayOutputStream()){
            byte[] b=new byte[8192]; int n;
            while((n=stream.read(b))!=-1)page.write(b,0,n);
            web.loadDataWithBaseURL("https://appassets.androidplatform.net/",page.toString("UTF-8"),"text/html","UTF-8",null);
        } catch(IOException e){finish();}
    }

    public final class Control {
        @JavascriptInterface public void send(String command,String selected,int semitones,int volume){
            runOnUiThread(()->{
                if(dead||!foreground)return;
                if(command.equals("stop")){cancel=true;return;}
                if(!mode.equals("idle"))return;
                if(!Arrays.asList("bright","deep","robot","raw","rvc").contains(selected))return;
                effect=selected;
                pitch=selected.equals("raw")?0:Math.max(-12,Math.min(12,semitones));
                gain=Math.max(0,Math.min(150,volume));
                try {dispatch(command);}
                catch(Exception e){notifyUser("操作失败，请检查设备和文件访问权限。");}
            });
        }
    }
    private void dispatch(String cmd) throws Exception {
        switch(cmd){
            case "record": case "monitor":
                if(checkSelfPermission(Manifest.permission.RECORD_AUDIO)!=PackageManager.PERMISSION_GRANTED) {
                    pending=cmd;
                    requestPermissions(new String[]{Manifest.permission.RECORD_AUDIO},MIC);
                    return;
                }
                if(cmd.equals("monitor")){
                    if(!hasHeadphones()){notifyUser("请先连接耳机，避免外放啸叫。");return;}
                    new AlertDialog.Builder(this).setTitle("开启耳机监听？")
                        .setMessage("请先调低音量。RVC 监听有明显延迟，速度不足会自动停止。")
                        .setNegativeButton("取消",null).setPositiveButton("开始", (d,w)->{
                            if(foreground&&mode.equals("idle")&&hasHeadphones())start("monitor",this::monitor);
                        }).show();
                } else start("record",this::record);
                break;
            case "play":
                if(dry!=null)start("play",()->{short[] data=convert();if(!cancel)play(data);});
                break;
            case "save":
                if(dry!=null)startActivityForResult(new Intent(Intent.ACTION_CREATE_DOCUMENT)
                    .setType("audio/wav").addCategory(Intent.CATEGORY_OPENABLE)
                    .putExtra(Intent.EXTRA_TITLE,"SANZO-"+System.currentTimeMillis()+".wav"),SAVE);
                break;
            case "import":
                startActivityForResult(new Intent(Intent.ACTION_OPEN_DOCUMENT).setType("*/*")
                    .addCategory(Intent.CATEGORY_OPENABLE),MODEL);
                break;
            case "wav":
                startActivityForResult(new Intent(Intent.ACTION_OPEN_DOCUMENT).setType("audio/*")
                    .addCategory(Intent.CATEGORY_OPENABLE),WAV);
                break;
            case "clear":
                dry=null;wet=null;notifyUser("已清空内存中的录音。");
                break;
            case "remove":
                new AlertDialog.Builder(this).setTitle("移除本机音色？").setMessage("仅移除应用内的模型副本，原文件保留。")
                    .setNegativeButton("取消",null).setPositiveButton("移除",(d,w)->start("remove",()->{
                        releaseEngine();Files.deleteIfExists(model.toPath());modelName="";wet=null;
                        getPreferences(0).edit().remove("voice").apply();
                        message="已移除音色。";
                    })).show();
                break;
        }
    }
    @Override public void onRequestPermissionsResult(int code,String[] permissions,int[] results){
        super.onRequestPermissionsResult(code,permissions,results);
        if(code!=MIC)return;
        if(results.length==0||results[0]!=PackageManager.PERMISSION_GRANTED){
            pending="";notifyUser("未获得麦克风权限，请在系统设置中授权后重试。");
        } else resumePending();
    }
    private void resumePending(){
        if(!foreground||pending.isEmpty()||checkSelfPermission(Manifest.permission.RECORD_AUDIO)!=PackageManager.PERMISSION_GRANTED)return;
        String cmd=pending;pending="";
        try {dispatch(cmd);}catch(Exception e){notifyUser("请重新点击录音。");}
    }
    @Override protected void onActivityResult(int request,int result,Intent data){
        super.onActivityResult(request,result,data);
        if(result!=RESULT_OK||data==null||data.getData()==null)return;
        Uri uri=data.getData();
        if(!"content".equals(uri.getScheme())){notifyUser("请选择系统文件管理器中的文件。");return;}
        if(request==MODEL)start("import",()->install(uri));
        if(request==WAV)start("wav",()->{
            notifyUser("正在读取 WAV…");
            try(InputStream in=getContentResolver().openInputStream(uri)){
                if(in==null)throw new IOException();
                short[] clip=WavInput.read(in,()->cancel);
                if(cancel)return;
                dry=clip;wet=null;
                message="WAV 已导入，可切换音色试听。";
            }catch(WavInput.FormatError e){throw new UserError(e.getMessage());}
            catch(IOException e){throw new UserError("无法读取完整的 WAV，请检查文件。");}
        });
        if(request==SAVE)start("save",()->{
            short[] dataOut=convert();
            if(cancel)return;
            OutputStream stream=getContentResolver().openOutputStream(uri,"wt");
            if(stream==null)throw new IOException();
            try(OutputStream out=new BufferedOutputStream(stream)){AudioMath.wav(out,dataOut);}
            message="已保存 48 kHz WAV 文件。";
        });
    }

    private interface Job {void run() throws Exception;}
    private void start(String name,Job job){
        if(dead||!mode.equals("idle"))return;
        mode=name;progress=0;peak=0;cancel=false;message="正在准备…";
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        publish();
        audio.execute(()->{
            try{job.run();}
            catch(OutOfMemoryError e){releaseEngine();message="手机内存不足，请关闭其他应用后重试。";}
            catch(Exception e){
                String detail=e instanceof UserError?e.getMessage():null;
                message=detail!=null?detail: name.equals("import")?"导入失败，请使用电脑端导出的可信 ONNX 文件。":
                        name.equals("save")?"导出失败，请检查存储空间。":"处理失败，请检查音频设备和模型。";
            } finally {
                if(cancel)message="已停止。";
                peak=0;progress=0;
                runOnUiThread(()->{
                    if(dead)return;
                    mode="idle";getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);publish();
                });
            }
        });
    }
    static class UserError extends IOException{UserError(String s){super(s);}}
    private void notifyUser(String s){message=s;publish();}
    private void publish(){
        runOnUiThread(()->{
            if(dead)return;
            try{
                JSONObject s=new JSONObject();
                short[] clip=dry;
                s.put("mode",mode).put("text",message).put("progress",progress).put("level",peak)
                 .put("seconds",clip==null?0:clip.length/(double)RATE).put("model",modelName);
                web.evaluateJavascript("window.update && window.update("+s+")",null);
            }catch(JSONException ignored){}
        });
    }
    private void meter(short[] block,int n){meter(block,0,n);}
    private void meter(short[] block,int offset,int n){
        long now=SystemClock.elapsedRealtime();
        if(now-lastUpdate<70)return;
        lastUpdate=now;
        int m=0;
        for(int i=offset;i<offset+n;i++)m=Math.max(m,Math.abs((int)block[i]));
        peak=(int)(100*Math.sqrt(m/32768.0));publish();
    }

    private boolean headphones(int type){
        return type==AudioDeviceInfo.TYPE_WIRED_HEADSET||type==AudioDeviceInfo.TYPE_WIRED_HEADPHONES||
            type==AudioDeviceInfo.TYPE_USB_HEADSET||type==AudioDeviceInfo.TYPE_BLUETOOTH_A2DP||
            type==AudioDeviceInfo.TYPE_BLUETOOTH_SCO||type==AudioDeviceInfo.TYPE_BLE_HEADSET;
    }
    private boolean hasHeadphones(){
        for(AudioDeviceInfo d:manager.getDevices(AudioManager.GET_DEVICES_OUTPUTS))if(headphones(d.getType()))return true;
        return false;
    }
    private AudioRecord input(boolean buffered) throws Exception{
        int channels=AudioFormat.CHANNEL_IN_MONO,fmt=AudioFormat.ENCODING_PCM_16BIT;
        int min=AudioRecord.getMinBufferSize(RATE,channels,fmt);
        if(min<=0)throw new UserError("当前麦克风不支持 48 kHz。");
        AudioRecord mic=new AudioRecord(MediaRecorder.AudioSource.MIC,RATE,channels,fmt,Math.max(min*2,buffered?RATE*4:7680));
        try{
            if(cancel||!foreground)throw new IOException();
            mic.startRecording();
            if(mic.getRecordingState()!=AudioRecord.RECORDSTATE_RECORDING)throw new IOException();
            return mic;
        }catch(Exception e){mic.release();throw new UserError("无法开启麦克风，请检查权限和占用情况。");}
    }
    private AudioTrack output(boolean monitor) throws Exception {
        int channels=AudioFormat.CHANNEL_OUT_MONO,fmt=AudioFormat.ENCODING_PCM_16BIT;
        int min=AudioTrack.getMinBufferSize(RATE,channels,fmt);
        if(min<=0)throw new IOException();
        AudioTrack track=new AudioTrack.Builder()
            .setAudioAttributes(new AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_MEDIA)
                .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH).build())
            .setAudioFormat(new AudioFormat.Builder().setSampleRate(RATE).setChannelMask(channels).setEncoding(fmt).build())
            .setBufferSizeInBytes(Math.max(min*2,monitor&&effect.equals("rvc")?RATE*2:7680)).build();
        try{
            if(monitor)track.setVolume(.22f);
            track.play();
            if(monitor){
                // A new stream may not have a route until the first write. Send only silence.
                short[] silence=new short[960];
                for(int i=0;i<15 && !cancel && track.getRoutedDevice()==null;i++){
                    if(track.write(silence,0,silence.length,AudioTrack.WRITE_BLOCKING)<=0)throw new IOException();
                    Thread.sleep(15);
                }
                requireHeadphones(track);
            }
            return track;
        }catch(Exception e){track.release();throw e;}
    }
    private int read(AudioRecord mic,short[] buf,int off,int len) throws IOException {
        int n=mic.read(buf,off,len,AudioRecord.READ_BLOCKING);
        if(n<=0)throw new UserError("麦克风读取中断。");
        return n;
    }
    private void requireHeadphones(AudioTrack player) throws UserError {
        AudioDeviceInfo route=player.getRoutedDevice();
        if(route==null||!headphones(route.getType()))throw new UserError("输出没有连接耳机，监听已停止。");
    }
    private void write(AudioTrack player,short[] buf,int n) throws IOException{
        for(int i=0;i<n&&!cancel;){
            requireHeadphones(player);
            int count=player.write(buf,i,Math.min(n-i,1920),AudioTrack.WRITE_BLOCKING);
            if(count<=0)throw new IOException();
            i+=count;
        }
    }
    private void record() throws Exception{
        short[] all=new short[RATE*30],b=new short[1920];
        int pos=0,max=0;
        AudioRecord mic=input(false);
        try{
            while(!cancel&&pos<all.length){
                int n=read(mic,b,0,Math.min(b.length,all.length-pos));
                for(int i=0;i<n;i++)max=Math.max(max,Math.abs((int)b[i]));
                System.arraycopy(b,0,all,pos,n);pos+=n;
                progress=100*pos/all.length;message="录音中 · "+(pos/RATE)+" / 30 秒";meter(b,n);
            }
        } finally {mic.release();}
        if(!foreground||dead)return;
        cancel=false;
        if(pos<RATE/2)throw new UserError("录音太短，请至少说半秒。");
        if(max<12)throw new UserError("没有收到声音，请检查麦克风权限和占用情况。");
        dry=Arrays.copyOf(all,pos);wet=null;message="录好了。切换音色后可反复试听。";
    }
    private void play(short[] pcm) throws Exception{
        notifyUser("正在试听 · "+effectLabel());
        AudioTrack player=output(false);
        try{
            for(int i=0;i<pcm.length&&!cancel;){
                int n=player.write(pcm,i,Math.min(1920,pcm.length-i),AudioTrack.WRITE_BLOCKING);
                if(n<=0)throw new IOException();
                i+=n;progress=100*i/pcm.length;
                meter(pcm,i-n,n);
            }
            long until=SystemClock.elapsedRealtime()+2500;
            while(!cancel&&player.getPlaybackHeadPosition()<pcm.length&&SystemClock.elapsedRealtime()<until)
                Thread.sleep(20);
        }finally{player.release();}
        message="试听结束，可切换音色再听一次。";
    }
    private String effectLabel(){return effect.equals("rvc")?"RVC":"本地效果";}
    private String wetKey="";
    private short[] convert() throws Exception{
        String key=effect+"/"+pitch+"/"+gain;
        if(wet!=null&&wetKey.equals(key))return wet;
        short[] data=dry.clone();
        if(!effect.equals("rvc")){
            new AudioMath.Effect().apply(data,data.length,effect,pitch,gain/100.0);
        } else {
            MobileVoice voice=load();
            float[] tail=new float[MobileVoice.FADE];
            for(int p=0;p<data.length;p+=MobileVoice.HOP){
                if(cancel)return data;
                int from=p-MobileVoice.LEFT;
                short[] x=new short[RATE];
                int src=Math.max(0,from),dest=src-from;
                System.arraycopy(dry,src,x,dest,Math.min(RATE-dest,dry.length-src));
                short[] y=voice.render(x,tail,pitch,gain/100.0);
                int used=Math.min(y.length,data.length-p);
                System.arraycopy(y,0,data,p,used);progress=100*(p+used)/data.length;
                notifyUser("正在本机变声 · "+progress+"%");
            }
        }
        wetKey=key;wet=data;return data;
    }
    private void monitor() throws Exception {
        boolean neural=effect.equals("rvc");
        MobileVoice voice=neural?load():null;
        if(cancel)return;
        AudioMath.Effect fx=new AudioMath.Effect();
        short[] b=new short[neural?RATE:960];
        float[] tail=new float[MobileVoice.FADE];
        AudioRecord mic=input(neural);
        try{
            AudioTrack player=output(true);
            try{
                notifyUser(neural?"RVC 监听 · 约一秒以上延迟":"耳机监听中 · 已降低播放音量");
                int slow=0;
                while(!cancel){
                    if(!neural){
                        int n=read(mic,b,0,b.length);
                        meter(b,n);fx.apply(b,n,effect,pitch,gain/100.0);write(player,b,n);
                    } else {
                        System.arraycopy(b,MobileVoice.HOP,b,0,RATE-MobileVoice.HOP);
                        for(int k=RATE-MobileVoice.HOP;k<RATE&&!cancel;){
                            int n=read(mic,b,k,Math.min(1920,RATE-k));k+=n;
                        }
                        if(cancel)break;
                        long start=SystemClock.elapsedRealtime();
                        short[] y=voice.render(b,tail,pitch,gain/100.0);
                        slow=SystemClock.elapsedRealtime()-start>800?slow+1:0;
                        if(slow>=2)throw new UserError("手机处理速度不足，请使用录音后变声。");
                        meter(y,y.length);write(player,y,y.length);
                    }
                }
            }finally{player.release();}
        }finally{mic.release();}
    }

    private void releaseEngine(){
        if(engine!=null){try{engine.close();}catch(Exception ignored){}engine=null;}
    }
    private MobileVoice load() throws Exception {
        if(!model.isFile())throw new UserError("请先导入电脑端转换的 ONNX 音色。");
        if(engine==null){notifyUser("正在载入本机模型…");engine=new MobileVoice(model);}
        return engine;
    }
    private void install(Uri uri) throws Exception {
        String label="RVC";
        try(android.database.Cursor c=getContentResolver().query(uri,new String[]{OpenableColumns.DISPLAY_NAME},null,null,null)){
            if(c!=null&&c.moveToFirst()&&c.getString(0)!=null)label=c.getString(0);
        }
        if(!label.toLowerCase(Locale.ROOT).endsWith(".onnx"))throw new UserError("请选择 SANZO 转换后的 .onnx 文件，手机无法直接打开 .pth。");
        File tmp=new File(getFilesDir(),"import.tmp");
        try{
            try(InputStream in=getContentResolver().openInputStream(uri);OutputStream out=new FileOutputStream(tmp)){
                if(in==null)throw new IOException();
                byte[] buf=new byte[262144];int n;long total=0;
                while((n=in.read(buf))!=-1) {
                    if(cancel)return;
                    total+=n;
                    if(total>750_000_000)throw new UserError("模型文件超出 750 MB。");
                    out.write(buf,0,n);
                    if(total%4194304<n)notifyUser("正在复制模型 · "+total/1000000+" MB");
                }
            }
            if(cancel)return;
            releaseEngine();notifyUser("正在检查模型并试运行…");
            MobileVoice candidate=new MobileVoice(tmp);
            try {
                candidate.test();
                if(cancel)return;
                Files.move(tmp.toPath(),model.toPath(),StandardCopyOption.ATOMIC_MOVE,StandardCopyOption.REPLACE_EXISTING);
                engine=candidate; // Keep the validated session for the first preview.
            } finally {
                if(engine!=candidate)candidate.close();
            }
            modelName=label;wet=null;
            getPreferences(0).edit().putString("voice",label).apply();
            message="音色导入成功，选择 RVC 开始试听。";
        }finally{tmp.delete();}
    }
    @Override protected void onResume(){super.onResume();foreground=true;resumePending();}
    @Override protected void onPause(){
        foreground=false;
        if(mode.equals("monitor")||mode.equals("play")||mode.equals("record"))cancel=true;
        super.onPause();
    }
    @Override protected void onDestroy(){
        dead=true;cancel=true;manager.unregisterAudioDeviceCallback(devices);
        audio.execute(this::releaseEngine);audio.shutdown();
        web.removeJavascriptInterface("Sanzo");web.destroy();super.onDestroy();
    }
}
