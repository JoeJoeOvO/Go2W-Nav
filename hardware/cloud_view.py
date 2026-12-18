"""Local viewer for the bounded Livox receiver. Sensor frame, no extrinsic assumptions."""
import math
import os
import struct
import sys
import tkinter as tk
from collections import deque

import numpy as np
from PIL import Image, ImageTk

W, H = 960, 550
MAGIC = b'GO2W-LIVOX-2\n'
HEADER = struct.Struct('<fIIIII')
DT = np.dtype([('xyz','<i4',(3,)), ('intensity','u1'), ('tag','u1')])
BG = '#0b1624'
FONT = 'Noto Sans CJK SC'


def unpack(buf):
    while len(buf) >= HEADER.size:
        elapsed, pc, imu, bad, preview, size = HEADER.unpack_from(buf)
        if size > 144000 or size % DT.itemsize or preview > pc:
            raise ValueError('数据长度异常，停止预览')
        end = HEADER.size + size
        if len(buf) < end:
            break
        xyz = np.frombuffer(bytes(buf[HEADER.size:end]), DT)['xyz'].astype('f') * .001
        del buf[:end]
        yield elapsed, pc, imu, bad, preview, xyz[np.any(xyz != 0, axis=1)]


def basis(yaw, pitch):
    c, s = math.cos(yaw), math.sin(yaw)
    a, b = math.cos(pitch), math.sin(pitch)
    return np.array([[c, s*b], [s, -c*b], [0, -a]], dtype='f')


def draw(xyz, axes, scale):
    pixels = np.empty((H,W,3),dtype='u1')
    pixels[:] = (11,22,36)
    uv = (xyz @ axes * scale + (W//2,H//2)).astype('i')
    x, y = uv.T
    mask = (x>=0) & (x<W-1) & (y>=0) & (y<H-1)
    x,y = x[mask],y[mask]
    # Fixed colour map by distance. Axes are those of the LiDAR, not the vehicle.
    d = np.linalg.norm(xyz[mask],axis=1).clip(0,8) / 8
    col = np.stack((60+190*d, 224-68*d, 250-177*d),axis=1).astype('u1')
    pixels[y,x] = pixels[y+1,x] = pixels[y,x+1] = col
    return Image.fromarray(pixels)


def main():
    stream = sys.stdin.buffer
    # Unbuffered stdin: do not lose bytes to a buffered readline before switching to os.read.
    first = bytearray()
    while len(first)<4096 and not first.endswith(MAGIC):
        ch = os.read(stream.fileno(),1)
        if not ch:
            sys.exit('未收到预览数据，请查看上面的 SSH 或端口提示。')
        first.extend(ch)
    if not first.endswith(MAGIC):
        sys.exit('预览连接未建立。')
    root = tk.Tk()
    root.title('Go2W  ·  Livox 点云预览')
    root.resizable(False,False)
    canvas = tk.Canvas(root,width=W,height=H,bg=BG,highlightthickness=0)
    canvas.pack()
    img = canvas.create_image(0,0,anchor='nw')
    cloud = deque(maxlen=4)
    buf = bytearray()
    view = [math.radians(-55), math.radians(32), 62.]
    last = [0.,0,0,0,0]
    total_points = [0]
    drag = [0,0]
    age = [0.]
    os.set_blocking(stream.fileno(), False)

    def redraw(done=False):
        rot = basis(*view[:2])
        scale = view[2]
        pts = np.concatenate(list(cloud)) if cloud else np.empty((0,3),'f')
        canvas.photo = ImageTk.PhotoImage(draw(pts,rot,scale))
        canvas.itemconfigure(img,image=canvas.photo)
        canvas.delete('overlay')

        def label(x,y,s,color='#c3d3e8',size=11,anchor='w'):
            canvas.create_text(x,y,text=s,font=(FONT,size),fill=color,anchor=anchor,tags='overlay')
        t,pc,imu,bad,preview = last
        canvas.create_rectangle(0,0,W,64,fill='#112437',outline='',tags='overlay')
        label(20,21,'LIVOX   /   雷达原始坐标系', '#f1f6ff',13)
        label(20,46,f'{sys.argv[1]}    ·    未校正安装倾角    ·    颜色按距离由蓝到橙',size=10)
        status = '已停止接收' if done else ('接收中' if pc and t-age[0] < .5 else '等待点云')
        label(W-18,20,'%s    %.1f s' % (status,t),'#63ecc7' if pc else '#ffcc80',12,'e')
        label(W-18,45,'点云包 %d     IMU 包 %d     拒收 %d' % (pc,imu,bad),anchor='e')
        if preview:
            label(20,84,'其中 %d 包校验字段为零，仅供预览' % preview,'#ffcc80')
        if not len(pts):
            message = '等待雷达数据' if not done else '未收到雷达数据'
            if pc:
                message = '当前抽样未检出非零坐标' if not total_points[0] else '最近未收到可显示的点'
            elif bad:
                message = '数据包已到达，但未通过检查。请查看终端的拒收统计'
            elif imu:
                message = '已收到 IMU，正在等待点云' if not done else '只收到了 IMU，未收到点云'
            label(W//2,H//2,message,'#ffcc80',14,'center')
        for vec,name,color in zip(rot,'XYZ',['#ff8686','#82eeac','#84aeff']):
            x,y = np.array([70,H-95])+vec*39
            canvas.create_line(70,H-95,x,y,fill=color,width=2,tags='overlay')
            label(x,y,name,color,10,'center')
        canvas.create_rectangle(0,H-42,W,H,fill='#112437',outline='',tags='overlay')
        label(18,H-21,'左键拖动旋转     滚轮缩放     R 复位     Esc 退出')
        label(W-18,H-21,'视野宽度 %.1f m     ·     抽样预览' % (W/scale),anchor='e')

    finished = [False]
    def poll():
        try:
            chunk = os.read(stream.fileno(), 262144)
        except BlockingIOError:
            chunk = None
        if chunk == b'':
            finished[0] = True
            t,pc,imu,bad,preview = last
            print('接收结束 %.1f 秒，校验通过点云包 %d，零校验字段预览包 %d，IMU 包 %d，拒收 %d，抽样非零点 %d。' %
                  (t,pc-preview,preview,imu,bad,total_points[0]),flush=True)
            redraw(True)
            return
        if chunk:
            buf.extend(chunk)
            changed = False
            for t,pc,imu,bad,preview,xyz in unpack(buf):
                if pc != last[1]:
                    age[0] = t
                last[:] = t,pc,imu,bad,preview
                total_points[0] += len(xyz)
                cloud.append(xyz)
                changed = True
            if changed:
                redraw()
        root.after(12,poll)

    def move(e):
        view[0] += (e.x-drag[0])*.01
        view[1] = max(-1.57,min(1.57,view[1]+(e.y-drag[1])*.01))
        drag[:] = e.x,e.y
        redraw(finished[0])

    def zoom(factor):
        view[2] = min(500,max(5,view[2]*factor))
        redraw(finished[0])

    def reset(_):
        view[:] = math.radians(-55),math.radians(32),62.
        redraw(finished[0])

    canvas.bind('<ButtonPress-1>',lambda e: drag.__setitem__(slice(None),[e.x,e.y]))
    canvas.bind('<B1-Motion>',move)
    canvas.bind('<Button-4>',lambda e: zoom(1.15))
    canvas.bind('<Button-5>',lambda e: zoom(1/1.15))
    root.bind('<r>',reset)
    root.bind('<Escape>',lambda _: root.destroy())
    redraw()
    poll()
    root.mainloop()


if __name__ == '__main__':
    main()
