"""Presentation for the frozen E-Whisker monitor."""
import tkinter as tk
from tkinter import ttk

from core import LABELS,KEYS
from waveforms import WaveformView

BG="#080f1b"
PANEL="#101b2c"
TEXT="#eaf1fb"
MUTED="#91a7c2"
COLORS={"idle":"#86a9e9","sandpaper":"#ffbd69","cardboard":"#62dbc0"}


def build_dashboard(app):
    r=app.root
    r.title("E-Whisker | Live Signal Lab")
    sw,sh=r.winfo_screenwidth(),r.winfo_screenheight()
    # Reserve room for the Windows title bar/taskbar at scaled display DPIs.
    r.geometry(f"{min(1440,sw-100)}x{min(900,sh-140)}+24+16")
    r.minsize(min(1060,sw-80),min(690,sh-160))
    r.configure(bg=BG)
    style=ttk.Style(r);style.theme_use("clam")
    style.configure("TFrame",background=BG)
    style.configure("TLabel",background=BG,foreground=TEXT,font=("Segoe UI",10))
    style.configure("TButton",font=("Segoe UI",10),padding=(10,6),background="#20314a",foreground=TEXT)
    style.map("TButton",background=[("active","#2d4666")])
    style.configure("TRadiobutton",background=BG,foreground=TEXT)
    style.configure("TNotebook",background=BG,borderwidth=0)
    style.configure("TNotebook.Tab",padding=(14,5))
    main=tk.Frame(r,bg=BG);main.pack(fill="both",expand=True,padx=22,pady=18)
    main.columnconfigure(0,weight=1);main.rowconfigure(3,weight=1)
    header=tk.Frame(main,bg=BG);header.grid(row=0,column=0,sticky="ew",pady=(0,12))
    tk.Label(header,text="E·WHISKER",bg=BG,fg=TEXT,font=("Segoe UI",25,"bold")).pack(side="left")
    tk.Label(header,text="TACTILE SIGNAL LAB",bg=BG,fg=MUTED,font=("Segoe UI",10)).pack(side="left",padx=16,pady=(8,0))
    tk.Label(header,text="  MODEL FROZEN  " if app.locked else "  TRAINING SESSION  ",bg="#10392f" if app.locked else "#3b2e16",fg="#75e5bd" if app.locked else "#ffcc79",font=("Segoe UI",10,"bold"),pady=6).pack(side="right")
    connection=ttk.Frame(main);connection.grid(row=1,column=0,sticky="ew")
    ttk.Label(connection,text="SENSOR").pack(side="left",padx=(0,10))
    app.port_box=ttk.Combobox(connection,textvariable=app.port,width=11)
    app.port_box.pack(side="left")
    ttk.Button(connection,text="Refresh",command=app.refresh_ports).pack(side="left",padx=6)
    ttk.Label(connection,text="Baud").pack(side="left",padx=(8,5))
    ttk.Entry(connection,textvariable=app.baud,width=9).pack(side="left")
    app.connect_button=ttk.Button(connection,text="Connect",command=app.connect)
    app.connect_button.pack(side="left",padx=8)
    ttk.Label(connection,text="All three raw channels · no display filtering").pack(side="right")
    ttk.Label(main,textvariable=app.status,wraplength=1250,foreground=MUTED).grid(row=2,column=0,sticky="ew",pady=(7,10))
    body=tk.Frame(main,bg=BG);body.grid(row=3,column=0,sticky="nsew")
    body.columnconfigure(0,weight=1);body.columnconfigure(1,minsize=300);body.rowconfigure(0,weight=1)
    app.waveform_view=WaveformView(body);app.waveform_view.grid(row=0,column=0,sticky="nsew",padx=(0,16))
    app.canvas=app.waveform_view.canvas
    app.canvas.bind("<Button-1>",lambda event:r.focus_set())
    side=tk.Frame(body,bg=PANEL,highlightbackground="#23334b",highlightthickness=1)
    side.grid(row=0,column=1,sticky="nsew")
    tk.Label(side,text="CURRENT MATERIAL",bg=PANEL,fg=MUTED,font=("Segoe UI",10,"bold")).pack(anchor="w",padx=18,pady=(14,6))
    app.class_label=tk.Label(side,textvariable=app.class_text,bg=PANEL,fg=TEXT,font=("Segoe UI",14,"bold"),wraplength=275,anchor="w",justify="left",height=2)
    app.class_label.pack(fill="x",padx=18,pady=(0,8))
    app.class_label.bind("<Button-1>",lambda event:r.focus_set())
    tk.Frame(side,bg="#23334b",height=1).pack(fill="x",padx=18,pady=4)
    app.score_vars={};app.score_labels={}
    for label in LABELS:
        card=tk.Frame(side,bg=PANEL);card.pack(fill="x",padx=18,pady=(8,2))
        tk.Label(card,text=label.upper(),bg=PANEL,fg=COLORS[label],font=("Segoe UI",10,"bold")).pack(side="left")
        app.score_labels[label]=tk.StringVar(value="—")
        tk.Label(card,textvariable=app.score_labels[label],bg=PANEL,fg=TEXT,font=("Consolas",13,"bold")).pack(side="right")
        app.score_vars[label]=tk.DoubleVar(value=0)
        name=f"{label}.Horizontal.TProgressbar"
        style.configure(name,troughcolor="#1e2c42",background=COLORS[label],bordercolor=PANEL,lightcolor=COLORS[label],darkcolor=COLORS[label])
        ttk.Progressbar(side,style=name,variable=app.score_vars[label],maximum=100).pack(fill="x",padx=18,pady=(1,3))
    tk.Label(side,text="Uncalibrated forest scores",bg=PANEL,fg=MUTED,font=("Segoe UI",9),justify="left").pack(anchor="w",padx=18,pady=(10,8))
    tabs=ttk.Notebook(main);tabs.grid(row=4,column=0,sticky="ew",pady=(12,0))
    collection=ttk.Frame(tabs,padding=(10,7));activity=ttk.Frame(tabs,padding=5)
    tabs.add(collection,text="Test recordings" if app.locked else "Recordings")
    tabs.add(activity,text="Activity & validation")
    modes=ttk.Frame(collection);modes.pack(fill="x")
    training=ttk.Radiobutton(modes,text="Training data",value="train",variable=app.phase,command=app.phase_changed)
    training.pack(side="left")
    if app.locked:training.configure(state="disabled")
    ttk.Radiobutton(modes,text="Held-out test data",value="test",variable=app.phase,command=app.phase_changed).pack(side="left",padx=14)
    for key,label in KEYS.items():
        chip=tk.Label(modes,text=f" {key.upper()} · {label} ",bg="#1b2a40",fg=COLORS[label],font=("Segoe UI",10,"bold"),pady=4)
        chip.pack(side="right",padx=4);chip.bind("<Button-1>",lambda event:r.focus_set())
    metadata=ttk.Frame(collection);metadata.pack(fill="x",pady=7)
    ttk.Label(metadata,text="Session").pack(side="left")
    ttk.Entry(metadata,textvariable=app.session,width=23).pack(side="left",padx=6)
    ttk.Label(metadata,text="Notes").pack(side="left",padx=(8,3))
    ttk.Entry(metadata,textvariable=app.notes).pack(side="left",fill="x",expand=True)
    actions=ttk.Frame(collection);actions.pack(fill="x")
    app.train_button=ttk.Button(actions,text="Train model",command=app.start_train)
    app.train_button.pack(side="left")
    if app.locked:app.train_button.configure(state="disabled")
    app.test_button=ttk.Button(actions,text="Evaluate tests",command=app.start_test)
    app.test_button.pack(side="left",padx=8)
    ttk.Label(actions,textvariable=app.record_status,wraplength=700).pack(side="left",padx=8)
    ttk.Label(collection,textvariable=app.count_text,foreground=MUTED).pack(anchor="w",pady=(5,0))
    app.output=tk.Text(activity,height=7,bg=PANEL,fg=TEXT,wrap="word",relief="flat",font=("Consolas",10))
    app.output.pack(fill="both",expand=True)
    ttk.Label(main,textvariable=app.health,foreground=MUTED).grid(row=5,column=0,sticky="ew",pady=(8,0))
    app.log(f"Dataset: {app.data}")
    if app.model:
        app.log(f"Model {app.model['model_id'][:10]} · {'frozen' if app.locked else 'training allowed'}")
        app.log(app.report_text(app.model["validation"],"Development validation"))
