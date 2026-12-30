"""X11 interaction helper restricted to the observed RealSense Viewer window."""
import ctypes as c
import subprocess
import sys
import time
from PIL import ImageGrab

lines = subprocess.check_output(['xwininfo','-root','-tree'], text=True).splitlines()
matches = [line for line in lines if '"RealSense Viewer' in line]
if len(matches) != 1:
    raise RuntimeError(f'Expected exactly one RealSense Viewer: {matches}')
wid = int(matches[0].strip().split()[0],16)
x = c.CDLL('libX11.so.6'); t = c.CDLL('libXtst.so.6')
x.XOpenDisplay.restype = c.c_void_p
d = x.XOpenDisplay(None)
x.XRaiseWindow.argtypes=[c.c_void_p,c.c_ulong]
x.XSetInputFocus.argtypes=[c.c_void_p,c.c_ulong,c.c_int,c.c_ulong]
x.XFlush.argtypes=[c.c_void_p]
t.XTestFakeMotionEvent.argtypes=[c.c_void_p,c.c_int,c.c_int,c.c_int,c.c_ulong]
t.XTestFakeButtonEvent.argtypes=[c.c_void_p,c.c_uint,c.c_int,c.c_ulong]
x.XRaiseWindow(d,wid); x.XSetInputFocus(d,wid,1,0); x.XFlush(d)
time.sleep(.2)
if sys.argv[1] == 'click':
    px,py=map(int,sys.argv[2:4])
    # Caller must use coordinates observed in a preceding screenshot.
    t.XTestFakeMotionEvent(d,-1,px,py,0)
    t.XTestFakeButtonEvent(d,1,1,0); t.XTestFakeButtonEvent(d,1,0,0)
    x.XFlush(d); time.sleep(.5)
elif sys.argv[1] == 'text':
    x.XStringToKeysym.argtypes=[c.c_char_p]; x.XStringToKeysym.restype=c.c_ulong
    x.XKeysymToKeycode.argtypes=[c.c_void_p,c.c_ulong]; x.XKeysymToKeycode.restype=c.c_uint
    t.XTestFakeKeyEvent.argtypes=[c.c_void_p,c.c_uint,c.c_int,c.c_ulong]
    for ch in sys.argv[2]:
        name={'/':'slash','.':'period','_':'underscore','-':'minus','\n':'Return'}.get(ch,ch)
        key=x.XKeysymToKeycode(d,x.XStringToKeysym(name.encode()))
        shift = ch.isupper() or ch=='_'
        if shift:t.XTestFakeKeyEvent(d,50,1,0)
        t.XTestFakeKeyEvent(d,key,1,0); t.XTestFakeKeyEvent(d,key,0,0)
        if shift:t.XTestFakeKeyEvent(d,50,0,0)
    x.XFlush(d); time.sleep(.4)
if sys.argv[1] == 'shot':
    ImageGrab.grab().save(sys.argv[2])
print(matches[0].strip())
