package io.sanzo.rvclive;
import org.junit.Test;
import static org.junit.Assert.*;
import java.io.*;
import java.nio.*;
import java.util.*;

public class AudioMathTest {
    private short[] tone(int hz) {
        short[] x=new short[48000];
        for(int i=0;i<x.length;i++)x[i]=(short)(Math.sin(i*2*Math.PI*hz/48000)*10000);
        return x;
    }
    @Test public void tracksPitchAndShift(){
        for(int hz:new int[]{85,180,300}){
            float[] x=AudioMath.downsample(tone(hz));
            assertEquals(16000,x.length);
            for(int shift:new int[]{-12,0,12}){
                float[] f=AudioMath.pitch(x,shift);
                assertEquals(100,f.length);
                assertEquals(hz*Math.pow(2,shift/12.),f[50],2);
                for(long bin:AudioMath.bins(f))assertTrue(bin>=1&&bin<=255);
            }
        }
    }
    @Test public void silence(){
        for(float x:AudioMath.pitch(new float[16000],0))assertEquals(0,x,0);
    }
    @Test public void rawAndMute(){
        short[] x=tone(250),copy=x.clone();
        new AudioMath.Effect().apply(x,x.length,"raw",0,1);
        assertArrayEquals(copy,x);
        new AudioMath.Effect().apply(x,x.length,"bright",5,0);
        assertArrayEquals(new short[x.length],x);
    }
    @Test public void chunkBoundaries(){
        short[] a=tone(200),b=a.clone();
        new AudioMath.Effect().apply(a,a.length,"bright",5,1);
        AudioMath.Effect stream=new AudioMath.Effect();
        for(int k=0;k<b.length;k+=960){
            short[] sub=Arrays.copyOfRange(b,k,k+960);
            stream.apply(sub,960,"bright",5,1);
            System.arraycopy(sub,0,b,k,960);
        }
        assertArrayEquals(a,b);
        assertFalse(Arrays.equals(a,tone(200)));
    }
    @Test public void wavHeader() throws Exception {
        ByteArrayOutputStream out=new ByteArrayOutputStream();
        AudioMath.wav(out,new short[]{-333,42});
        ByteBuffer wav=ByteBuffer.wrap(out.toByteArray()).order(ByteOrder.LITTLE_ENDIAN);
        assertEquals(48,wav.limit());
        assertEquals(40,wav.getInt(4));
        assertEquals(1,wav.getShort(22));
        assertEquals(48000,wav.getInt(24));
        assertEquals(4,wav.getInt(40));
        assertEquals(-333,wav.getShort(44));
    }
    @Test public void importedAudioRoundTrips() throws Exception {
        short[] input=tone(193);
        ByteArrayOutputStream file=new ByteArrayOutputStream();
        AudioMath.wav(file,input);
        assertArrayEquals(input,WavInput.read(new ByteArrayInputStream(file.toByteArray()),()->false));
    }
    @Test public void importStereoAndResample() throws Exception {
        short[] data=new short[44100*2];
        for(int i=0;i<data.length;i+=2){data[i]=-2000;data[i+1]=6000;}
        ByteArrayOutputStream file=new ByteArrayOutputStream();
        AudioMath.wav(file,data);
        ByteBuffer bytes=ByteBuffer.wrap(file.toByteArray()).order(ByteOrder.LITTLE_ENDIAN);
        bytes.putShort(22,(short)2).putInt(24,44100).putInt(28,176400).putShort(32,(short)4);
        short[] mono=WavInput.read(new ByteArrayInputStream(bytes.array()),()->false);
        assertEquals(48000,mono.length);
        for(short s:mono)assertEquals(2000,s);
    }
    @Test public void corruptAndCancelledImportsFail() throws Exception {
        ByteArrayOutputStream file=new ByteArrayOutputStream();
        AudioMath.wav(file,tone(175));
        byte[] data=file.toByteArray();
        assertThrows(InterruptedIOException.class,()->WavInput.read(new ByteArrayInputStream(data),()->true));
        assertThrows(EOFException.class,()->WavInput.read(new ByteArrayInputStream(data,0,52),()->false));
        data[34]=24;
        assertThrows(WavInput.FormatError.class,()->WavInput.read(new ByteArrayInputStream(data),()->false));
        data[34]=16;
        ByteBuffer.wrap(data).order(ByteOrder.LITTLE_ENDIAN).putInt(40,Integer.MAX_VALUE);
        assertThrows(WavInput.FormatError.class,()->WavInput.read(new ByteArrayInputStream(data),()->false));
    }
}
