"""Print bounded metadata about two known historical projects. Never import or start them."""
from pathlib import Path
import re
from collections import Counter

root = Path.home() / "go2w_mid360_ws"
secret = re.compile(r"passw|token|secret|credential|private.key|api.key|@|://|ssh |sudo ", re.I)
params = re.compile(r"^\s*(?:[\w.-]*(?:topic|odom|frame_id|lidar_type|imu_type|imu_en|time_sync|timestamp_unit|extrin|point_port|imu_port|lidar_port|scan_rate|time_offset|time_unit|publish_freq)[\w.-]*)[\x22']?\s*[:=]",re.I)

def lines(p):
    if p.is_symlink() or not p.is_file() or p.stat().st_size > 512000:
        return
    with p.open('r',errors='replace') as stream:
        for i, line in enumerate(stream):
            if i>1500:
                break
            if not secret.search(line):
                yield line.strip()[:140]

def files(p,depth=2):
    if p.is_dir() and not p.is_symlink():
        for f in sorted(p.iterdir()):
            if f.is_symlink():
                continue
            if f.is_file():
                yield f
            elif depth>0:
                yield from files(f,depth-1)

def inspect(d):
    print('===',d.name,'===')
    if not d.is_dir() or d.is_symlink():
        print('未找到普通目录')
        return
    for name in ('src','install','config','run','logs','raw','analysis','dynamic','hand_runtime'):
        p=d/name
        if p.is_dir() and not p.is_symlink():
            print(name, ' '.join(sorted(i.name for i in p.iterdir() if not i.name.startswith(('.', '_')))[:12])[:250])
    unique=set()
    for f in files(d/'config'):
        if f.suffix.lower() not in {'.json','.yaml','.yml','.toml','.cfg','.ini'}:
            continue
        vals=[]
        for l in lines(f):
            if params.search(l.lstrip('"').lstrip("'")) and l not in unique:
                vals.append(l)
                unique.add(l)
        if vals:
            print(f.name, ' | '.join(vals)[:550])
        if len(unique)>30:
            break
    samples=list(files(d/'raw'))
    print('raw',dict(Counter(f.suffix for f in samples).most_common(8)))
    if samples:
        print('首个文件',samples[0].name,samples[0].stat().st_size,'bytes')
    hits=[]
    for f in files(d/'src',4):
        if f.suffix not in {'.cpp','.cc','.h','.hpp','.py'}:
            continue
        if any('g2wvox' in line.lower() for line in lines(f)):
            hits.append(str(f.relative_to(d)))
            if len(hits)>=8:
                break
    print('引用 g2wvox 的源码', ' '.join(hits) or '未找到')

for name in ('hand_20261214_1811','latency_20261214_1836'):
    try:
        inspect(root/name)
    except OSError as exc:
        print('读取目录失败',exc.strerror)


def records():
    import csv
    d = root/'hand_20261214_1811'
    for base in (d/'raw/test01', d/'dynamic/walk01'):
        if not base.is_dir() or base.is_symlink():
            continue
        fs = list(files(base))
        print(base.name,dict(Counter(f.suffix for f in fs).most_common(10)))
        for f in [x for x in fs if x.suffix in ('.raw','.bin','.csv','.db3','.json','.jsonl','.txt','.pcd')][:10]:
            print(str(f.relative_to(base)),f.stat().st_size,'bytes')
            if f.suffix != '.csv':
                continue
            with f.open(errors='replace') as stream:
                head=stream.readline(4096)
                if not re.match('^[a-zA-Z_#]',head) or secret.search(head):
                    continue
                cols=next(csv.reader([head]))
                print('列名',head.strip()[:420])
                inds=[i for i,c in enumerate(cols) if re.search('odom|pose|stamp|time|^t$|_ns$|^p[xyz]$|^q[wxyz]$|^v[xyz]$', c,re.I)]
                if inds:
                    n=0
                    first=last=None
                    for row in csv.reader(stream):
                        if len(row)!=len(cols):
                            continue
                        try:
                            values=[float(row[i]) for i in inds[:14]]
                        except ValueError:
                            continue
                        if first is None:
                            first=values
                        last=values
                        n+=1
                        if n>=20000:
                            break
                    print('数值行数(上限20000)',n,'选列',[cols[i] for i in inds[:14]],'首末',first,last)
        for f in [x for x in fs if x.suffix=='.g2wvox'][:1]:
            with f.open('rb') as stream:
                b=stream.read(40)
                print('帧头', b.hex())
    src=d/'src/go2w_mid360_probe/src/mid360_voxel_probe_node.cpp'
    if not src.is_symlink() and src.is_file():
        print('写帧格式线索')
        shown=0
        for line in lines(src):
            if re.search(r'g2wvox|[.]write\(|magic|write_scalar|write_binary|write_pod|[.]csv|[Oo]dometry|struct .*Header',line):
                print(line)
                shown+=1
                if shown>=32:
                    break

records()
