"""Raw-sample waveform rendering with peak-preserving screen compression."""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk
import numpy as np

CHANNEL_COLORS=("#54d8ef","#ffbd69","#b6a0ff")


def peak_indices(values, columns):
    values=np.asarray(values)
    if len(values)<=max(2,columns*2):
        return np.arange(len(values))
    edges=np.linspace(0,len(values),max(1,columns)+1,dtype=int)
    selected=[]
    for lo,hi in zip(edges,edges[1:]):
        if hi<=lo: continue
        part=values[lo:hi]
        selected.extend(sorted({lo,hi-1,lo+int(part.argmin()),lo+int(part.argmax())}))
    return np.asarray(selected,dtype=int)


class WaveformView(tk.Frame):
    def __init__(self,master):
        super().__init__(master,bg="#101b2c",highlightbackground="#23334b",highlightthickness=1)
        self.duration=tk.StringVar(value="2 s")
        self.scale=tk.StringVar(value="Shared AC")
        self.paused=False
        self.frozen=None
        self.latest=None
        header=tk.Frame(self,bg="#101b2c")
        header.pack(fill="x",padx=16,pady=(14,5))
        tk.Label(header,text="LIVE SENSOR WAVEFORMS",bg="#101b2c",fg="#e9f1fc",font=("Segoe UI",12,"bold")).pack(side="left")
        self.pause_button=ttk.Button(header,text="Pause display",command=self.toggle_pause)
        self.pause_button.pack(side="right",padx=(6,0))
        ttk.Combobox(header,textvariable=self.scale,values=("Shared AC","Individual AC","Raw ADC"),width=15,state="readonly").pack(side="right",padx=5)
        ttk.Combobox(header,textvariable=self.duration,values=("0.25 s","0.5 s","1 s","2 s","5 s","10 s"),width=7,state="readonly").pack(side="right")
        self.caption=tk.StringVar(value="Full raw readings · shared amplitude scale · no smoothing")
        tk.Label(self,textvariable=self.caption,bg="#101b2c",fg="#91a7c2",font=("Segoe UI",9),anchor="w").pack(fill="x",padx=16,pady=(0,5))
        self.canvas=tk.Canvas(self,bg="#101b2c",highlightthickness=0,height=450)
        self.canvas.pack(fill="both",expand=True,padx=8,pady=(0,8))
        self.lines=[self.canvas.create_line(0,0,0,0,fill=color,width=1.25) for color in CHANNEL_COLORS]

    def toggle_pause(self):
        self.paused=not self.paused
        self.frozen=self.latest if self.paused else None
        self.pause_button.configure(text="Resume display" if self.paused else "Pause display")

    def draw(self,samples,timestamps):
        if not self.paused:
            self.latest=(np.asarray(samples,dtype=float),np.asarray(timestamps,dtype=np.int64))
        data=self.frozen if self.paused else self.latest
        canvas=self.canvas
        width=max(200,canvas.winfo_width());height=max(200,canvas.winfo_height())
        canvas.delete("axes")
        if data is None or len(data[0])<2:
            for line in self.lines: canvas.itemconfigure(line,state="hidden")
            canvas.create_text(width/2,height/2,text="Waiting for fresh sensor readings",fill="#91a7c2",font=("Segoe UI",13),tags="axes")
            return
        a,t=data
        duration=float(self.duration.get().split()[0])
        if len(t)==len(a):
            start=int(np.searchsorted(t,t[-1]-int(duration*1e9),side="left"))
            a=a[start:];t=t[start:]
        if len(a)<2: return
        elapsed=max(1e-9,(int(t[-1])-int(t[0]))/1e9) if len(t)==len(a) else duration
        rate=(len(a)-1)/elapsed
        mode=self.scale.get()
        centered=a-np.median(a,axis=0)
        shared=max(10,float(np.abs(centered).max())*1.08)
        left,right,top,bottom=72,width-20,28,height-28
        band=(bottom-top)/3
        plot_width=max(1,int(right-left))
        self.caption.set(f"{'DISPLAY PAUSED · ' if self.paused else ''}{len(a):,} raw readings · ~{rate:,.0f}/s host arrivals · {mode} · no smoothing")
        for fraction in np.linspace(0,1,5):
            x=left+fraction*(right-left)
            canvas.create_line(x,top-8,x,bottom,fill="#1d2c42",tags="axes")
            canvas.create_text(x,height-12,text=f"{(fraction-1)*elapsed:.2f}s",fill="#758da9",font=("Segoe UI",8),tags="axes")
        for c,color in enumerate(CHANNEL_COLORS):
            y_top=top+c*band+10;y_bottom=top+(c+1)*band-22;center=(y_top+y_bottom)/2
            values=a[:,c] if mode=="Raw ADC" else centered[:,c]
            extent=shared if mode=="Shared AC" else max(10,float(np.abs(values).max())*1.08)
            if mode=="Raw ADC":
                lo,hi=0.,4095.
            else:
                lo,hi=-extent,extent
            for value in (lo,(lo+hi)/2,hi):
                y=y_bottom-(value-lo)/(hi-lo)*(y_bottom-y_top)
                canvas.create_line(left,y,right,y,fill="#26374f" if value==(lo+hi)/2 else "#1b2a40",tags="axes")
                canvas.create_text(left-8,y,text=f"{value:.0f}",anchor="e",fill="#7891ae",font=("Consolas",8),tags="axes")
            canvas.create_text(10,center,text=f"W{c+1}",anchor="w",fill=color,font=("Segoe UI",12,"bold"),tags="axes")
            rms=float(a[:,c].std());p2p=float(np.ptp(a[:,c]))
            canvas.create_text(right,y_top-11,text=f"RMS {rms:.1f}   P-P {p2p:.0f} counts",anchor="e",fill=color,font=("Consolas",9),tags="axes")
            ids=peak_indices(values,plot_width)
            xx=left+ids/max(1,len(values)-1)*(right-left)
            yy=y_bottom-(values[ids]-lo)/(hi-lo)*(y_bottom-y_top)
            coordinates=np.column_stack((xx,yy)).ravel().tolist()
            canvas.coords(self.lines[c],*coordinates)
            canvas.itemconfigure(self.lines[c],state="normal")
