package io.sanzo.rvclive;

import java.io.*;
import java.util.Arrays;

final class AudioMath {
    static final int RATE = 48000;
    static short limit(double y) {
        return (short)Math.max(-31784, Math.min(31784, Math.round(y)));
    }

    // Two smoothly overlapping delay taps keep output duration unchanged.
    static final class Effect {
        private final short[] ring = new short[2048];
        private int head;
        private double phase, carrier;
        private double tap(double p) {
            double read = head - 2 - 1920*p;
            int i = (int)Math.floor(read);
            return ring[i & 2047] + (read-i)*(ring[(i+1)&2047]-ring[i&2047]);
        }
        void apply(short[] pcm, int length, String preset, int pitch, double gain) {
            double step = (1-Math.pow(2, pitch/12.0))/1920;
            for (int i=0;i<length;i++) {
                ring[head] = pcm[i];
                double sample = pcm[i];
                if (pitch!=0) {
                    double a = .5-.5*Math.cos(phase*2*Math.PI);
                    sample = a*tap(phase)+(1-a)*tap((phase+.5)%1);
                    phase = (phase+step+1)%1;
                }
                if ("robot".equals(preset)) {
                    sample *= .35 + .75*Math.sin(2*Math.PI*carrier);
                    carrier = (carrier+79.0/RATE)%1;
                }
                pcm[i] = limit(sample*gain);
                head=(head+1)&2047;
            }
        }
    }

    // All mobile inference uses the same 48 kHz input and 16 kHz HuBERT rate.
    private static final double[] TAPS = makeFilter();
    private static double[] makeFilter() {
        double[] taps = new double[49];
        double sum=0;
        for (int i=-24;i<=24;i++) {
            double h=i==0?.30:Math.sin(.30*Math.PI*i)/(Math.PI*i);
            taps[i+24]=h*(.54+.46*Math.cos(i*Math.PI/24));
            sum+=taps[i+24];
        }
        for(int i=0;i<taps.length;i++)taps[i]/=sum*32768.0;
        return taps;
    }
    static float[] downsample(short[] block) {
        float[] out=new float[block.length/3];
        for(int i=0;i<out.length;i++) {
            double v=0;
            for(int j=0;j<TAPS.length;j++) {
                int k=i*3+j-24;
                if(k>=0 && k<block.length) v+=block[k]*TAPS[j];
            }
            out[i]=(float)v;
        }
        return out;
    }

    static float[] pitch(float[] x, int shift) {
        int n=x.length/160;
        float[] raw=new float[n], hz=new float[n];
        double[] frame=new double[640], score=new double[322];
        for(int i=0;i<n;i++) {
            double sum=0, power=0;
            for(int j=0;j<640;j++) {
                int k=i*160+j-320;
                frame[j]=k<0||k>=x.length?0:x[k];
                sum+=frame[j];
            }
            for(int j=0;j<640;j++) {
                frame[j]-=sum/640;
                power+=frame[j]*frame[j];
            }
            if(power<.0003) continue;
            double peak=0, left=power,right=power;
            for(int lag=1;lag<=321;lag++) {
                left-=frame[640-lag]*frame[640-lag];
                right-=frame[lag-1]*frame[lag-1];
                if(lag<15) continue;
                double dot=0;
                for(int j=0;j<640-lag;j++)dot+=frame[j]*frame[j+lag];
                score[lag]=2*dot/(left+right+1e-8);
            }
            for(int k=16;k<=320;k++)
                if(score[k]>score[k-1] && score[k]>=score[k+1])peak=Math.max(peak,score[k]);
            for(int k=16;k<=320;k++) {
                double a=score[k-1],b=score[k],c=score[k+1];
                if(b>a && b>=c && b>=Math.max(.52,.9*peak)) {
                    double d=Math.max(-.5,Math.min(.5,(a-c)/(2*(a-2*b+c)+1e-8)));
                    raw[i]=(float)(16000/(k+d)); break;
                }
            }
        }
        for(int i=0;i<n;i++) {
            float a=raw[Math.max(0,i-1)],b=raw[i],c=raw[Math.min(n-1,i+1)];
            hz[i]=(float)((a+b+c-Math.max(a,Math.max(b,c))-Math.min(a,Math.min(b,c)))*Math.pow(2,shift/12.0));
        }
        return hz;
    }

    static long[] bins(float[] hz) {
        long[] p=new long[hz.length];
        double base=Math.log1p(50.0/700);
        for(int i=0;i<p.length;i++) {
            double bin=1+254*(Math.log1p(hz[i]/700.0)-base)/(Math.log1p(1100.0/700)-base);
            p[i]=Math.max(1,Math.min(255,Math.round(bin)));
        }
        return p;
    }

    private static void le(OutputStream s,int value,int bytes) throws IOException {
        for(int i=0;i<bytes;i++) s.write((value >>> (8*i)) & 255);
    }

    static void wav(OutputStream out,short[] data) throws IOException {
        out.write(new byte[]{82,73,70,70});
        le(out,36+data.length*2,4);
        out.write(new byte[]{87,65,86,69,102,109,116,32});
        le(out,16,4); le(out,1,2); le(out,1,2); le(out,RATE,4); le(out,RATE*2,4);
        le(out,2,2); le(out,16,2);
        out.write(new byte[]{100,97,116,97}); le(out,data.length*2,4);
        for(short sample:data) le(out,sample,2);
    }
}
