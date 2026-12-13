package io.sanzo.rvclive;

import android.Manifest;
import android.content.Context;
import android.os.SystemClock;
import android.webkit.WebView;
import androidx.test.core.app.ActivityScenario;
import androidx.test.ext.junit.runners.AndroidJUnit4;
import androidx.test.platform.app.InstrumentationRegistry;
import androidx.test.rule.GrantPermissionRule;
import java.io.*;
import java.nio.file.*;
import java.util.concurrent.*;
import org.junit.*;
import org.junit.runner.RunWith;
import static org.junit.Assert.*;

@RunWith(AndroidJUnit4.class)
public class PreviewTest {
    @Rule public GrantPermissionRule microphone = GrantPermissionRule.grant(Manifest.permission.RECORD_AUDIO);

    private String js(ActivityScenario<MainActivity> screen, String expression) throws Exception {
        BlockingQueue<String> value=new ArrayBlockingQueue<>(1);
        screen.onActivity(a->{
            WebView w=a.findViewById(android.R.id.custom);
            w.evaluateJavascript(expression,s->value.offer(String.valueOf(s)));
        });
        return value.poll(5, TimeUnit.SECONDS);
    }
    private void until(ActivityScenario<MainActivity> screen, String condition) throws Exception {
        for(int i=0;i<100;i++) {
            if("true".equals(js(screen,condition)))return;
            SystemClock.sleep(100);
        }
        fail(condition+" / "+js(screen,"document.body.innerText"));
    }
    @Test public void offlineControlsAndMicrophone() throws Exception {
        try(ActivityScenario<MainActivity> screen=ActivityScenario.launch(MainActivity.class)) {
            until(screen,"typeof window.update==='function' && typeof window.Sanzo.send==='function'");
            until(screen,"document.body.scrollWidth<=innerWidth && state.mode==='idle'");
            js(screen,"document.querySelector('[data-id=rvc]').click()");
            until(screen,"$('monitor').disabled && $('play').disabled && !$('import').disabled");
            until(screen,"!$('quick').hidden && !$('wav').disabled && document.body.scrollWidth<=innerWidth");
            js(screen,"document.querySelector('#quick button').click()");
            until(screen,"$('pitch').value==='8' && $('note').textContent==='+8 半音'");
            js(screen,"document.querySelector('[data-id=deep]').click()");
            until(screen,"$('quick').hidden && $('pitch').value==='-4' && !$('record').disabled");
            // Headless audio devices may deliver a whole silent clip between two polls.
            // Observe all native updates, including the initial record state and final result.
            js(screen,"window.sawRecord=false; window.finishedByUI=false;"+
                "const originalUpdate=window.update; window.update=d=>{originalUpdate(d);"+
                "if(d.mode==='record'&&!$('stop').hidden){window.sawRecord=true;"+
                "if(d.progress>=4&&!window.finishedByUI){window.finishedByUI=true;$('stop').click()}}};"+
                "$('record').click()");
            until(screen,"window.sawRecord && state.mode==='idle' && !$('record').hidden && $('stop').hidden");
            // The silence-specific error requires a successful AudioRecord read of >= 0.5 s.
            // A permission failure, broken recorder, or empty short read must fail the test.
            until(screen,"(state.seconds===0 && state.text.startsWith('没有收到声音') && $('play').disabled) || "+
                "(state.seconds>=0.5 && !$('play').disabled && (window.finishedByUI || state.seconds===30))");
        }
    }

    @Test public void syntheticInference() throws Exception {
        Context test=InstrumentationRegistry.getInstrumentation().getContext();
        Context app=InstrumentationRegistry.getInstrumentation().getTargetContext();
        File file=new File(app.getCacheDir(),"signal.onnx");
        try(InputStream input=test.getAssets().open("signal.onnx")){
            Files.copy(input,file.toPath(),StandardCopyOption.REPLACE_EXISTING);
            try(MobileVoice graph=new MobileVoice(file)){
                graph.test();
                short[] x=new short[MobileVoice.BLOCK];
                java.util.Arrays.fill(x,(short)1200);
                short[] y=graph.render(x,new float[MobileVoice.FADE],0,0.5);
                assertEquals(MobileVoice.HOP,y.length);
                assertEquals(600,y[4800],2);
                assertEquals(0,y[0]);
            }
        }finally{file.delete();}
    }
}
