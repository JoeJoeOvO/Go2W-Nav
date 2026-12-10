"""Interval command grid and process-shared reservation ledger (no simulator imports)."""
import sqlite3
import numpy as np

OPERATIONS = ('vx','vy','yaw','gait','height','frequency','clearance','roll','pitch')
WEIGHTS = np.array([.20,.10,.25,.20,.05,.05,.05,.05,.05])
FIELDS = ('vx','vy','yaw','height','frequency','clearance','roll','pitch')
COMMAND_INDEX = (0,1,2,3,4,9,10,11)
SHAPES = ((12,10,3,6,5,1,8,8),(12,10,12,6,5,2,8,8),(12,10,12,6,5,2,8,8))
SIZES = tuple(int(np.prod(s)) for s in SHAPES)
OFFSETS = (0,SIZES[0],SIZES[0]+SIZES[1])
TOTAL = sum(SIZES)
ROLLING_YAW_LIMIT = 0.2

def edges(gait):
    return (np.linspace(-3,3,13),np.linspace(-1,1,11),
            np.linspace(-ROLLING_YAW_LIMIT,ROLLING_YAW_LIMIT,4) if gait==0 else np.linspace(-np.pi,np.pi,13),
            np.linspace(.22,.46,7),np.linspace(1.5,4,6),
            np.array([0.,0.]) if gait==0 else np.linspace(0,.1,3),
            np.linspace(-np.pi/9,np.pi/9,9),np.linspace(-np.pi/9,np.pi/9,9))

def encode(gait,bins):return OFFSETS[gait]+int(np.ravel_multi_index(tuple(bins),SHAPES[gait]))
def decode(cell):
    gait=0 if cell<OFFSETS[1] else 1 if cell<OFFSETS[2] else 2
    return gait,np.array(np.unravel_index(cell-OFFSETS[gait],SHAPES[gait]))
def locate(gait,command):
    return encode(gait,[min(max(int(np.searchsorted(e,command[j],side='right')-1),0),len(e)-2) for e,j in zip(edges(gait),COMMAND_INDEX)])
def sample(cell,rng,previous=None,operation=None):
    gait,bins=decode(cell);c=np.zeros(12) if previous is None else np.array(previous,copy=True)
    for k,(e,j) in enumerate(zip(edges(gait),COMMAND_INDEX)):
        if previous is None or operation==FIELDS[k]:c[j]=rng.uniform(e[bins[k]],e[bins[k]+1])
    if operation=='gait':
        c[2]=np.clip(c[2],-ROLLING_YAW_LIMIT,ROLLING_YAW_LIMIT) if gait==0 else c[2]
        c[9]=0. if gait==0 else (.05 if previous[8]==1 else previous[9])
    c[5:8]=[(0,0,0),(.5,0,0),(0,0,.5)][gait];c[8]=1. if gait==0 else .5
    if gait==0:c[9]=0.
    assert locate(gait,c)==cell
    return c

def neighbors(cell,command,operation):
    gait,bins=decode(cell)
    if operation=='gait':
        result=[]
        for target in range(3):
            if target==gait:continue
            c=command.copy();c[2]=np.clip(c[2],-ROLLING_YAW_LIMIT,ROLLING_YAW_LIMIT) if target==0 else c[2]
            c[9]=0 if target==0 else (.05 if gait==0 else c[9])
            result.append(locate(target,c))
        return result
    k=FIELDS.index(operation);result=[]
    for delta in (-1,1):
        b=bins.copy();b[k]+=delta
        if 0<=b[k]<SHAPES[gait][k]:result.append(encode(gait,b))
    return result

class Ledger:
    """SQLite transactions coordinate local multi-process collectors sharing one DB.

    No automatic lease expiry: crashed-worker reservations require explicit recovery.
    Use separate output folders and worker IDs, and the SAME local DB across GPU workers.
    """
    def __init__(self,path,seed,worker):
        self.rng=np.random.default_rng(seed);self.worker=worker
        self.db=sqlite3.connect(str(path),timeout=120,isolation_level=None)
        self.db.execute('PRAGMA journal_mode=WAL');self.db.execute('PRAGMA busy_timeout=120000')
        self.db.executescript('CREATE TABLE IF NOT EXISTS cells(id INTEGER PRIMARY KEY, frames INTEGER NOT NULL DEFAULT 0, failures INTEGER NOT NULL DEFAULT 0, attempts INTEGER NOT NULL DEFAULT 0); CREATE TABLE IF NOT EXISTS reservations(cell INTEGER PRIMARY KEY,owner TEXT UNIQUE NOT NULL,gait INTEGER NOT NULL); CREATE TABLE IF NOT EXISTS gait_counts(gait INTEGER PRIMARY KEY,frames INTEGER NOT NULL); CREATE TABLE IF NOT EXISTS workers(name TEXT PRIMARY KEY); CREATE INDEX IF NOT EXISTS reservation_gait ON reservations(gait);')
        for g in range(3):self.db.execute('INSERT OR IGNORE INTO gait_counts VALUES (?,0)',(g,))
        self.db.execute('INSERT INTO workers VALUES (?)',(worker,))
    def reserve_many(self,requests):
        result=[];self.db.execute('BEGIN IMMEDIATE')
        try:
            for env,cell,command in requests:
                owner=f'{self.worker}:{env}';self.db.execute('DELETE FROM reservations WHERE owner=?',(owner,))
                initial=cell is None;operation='initial';selected=None
                if initial:
                    counts=np.array([self.db.execute('SELECT frames FROM gait_counts WHERE gait=?',(g,)).fetchone()[0]+150*self.db.execute('SELECT COUNT(*) FROM reservations WHERE gait=?',(g,)).fetchone()[0] for g in range(3)])
                    gait=int(self.rng.choice(np.flatnonzero(counts==counts.min())))
                    candidates=(OFFSETS[gait]+self.rng.integers(SIZES[gait],size=64)).tolist()
                    operations=[('initial',candidates)]
                else:
                    # Weighted order without replacement: unavailable operations are redrawn.
                    order=self.rng.choice(len(OPERATIONS),len(OPERATIONS),replace=False,p=WEIGHTS)
                    operations=[(OPERATIONS[k],neighbors(cell,command,OPERATIONS[k])) for k in order]
                for op,candidates in operations:
                    choices=[]
                    for candidate in set(candidates):
                        if self.db.execute('SELECT 1 FROM reservations WHERE cell=?',(candidate,)).fetchone():continue
                        row=self.db.execute('SELECT frames,failures FROM cells WHERE id=?',(candidate,)).fetchone() or (0,0)
                        # Failure penalty prevents endless retries of infeasible grids.
                        g,_=decode(candidate);gf=self.db.execute('SELECT frames FROM gait_counts WHERE gait=?',(g,)).fetchone()[0]
                        choices.append(((row[0]+150*row[1],gf if op=='gait' else 0,self.rng.random()),candidate))
                    if choices:
                        selected=min(choices)[1];operation=op;break
                if selected is None:
                    if initial:raise RuntimeError('No free initialization candidate; retry with a larger candidate pool')
                    # Preserve locality: hold current command if all neighbors are occupied.
                    selected=cell;operation='hold_busy'
                g,_=decode(selected);self.db.execute('INSERT INTO reservations VALUES (?,?,?)',(selected,owner,g));self.db.execute('INSERT OR IGNORE INTO cells(id) VALUES (?)',(selected,));self.db.execute('UPDATE cells SET attempts=attempts+1 WHERE id=?',(selected,))
                values=command.copy() if operation=='hold_busy' else sample(selected,self.rng,command,operation)
                result.append((env,selected,values,operation))
            self.db.execute('COMMIT');return result
        except Exception:self.db.execute('ROLLBACK');raise
    def finish_many(self,rows):
        self.db.execute('BEGIN IMMEDIATE')
        try:
            for env,cell,frames,failed in rows:
                owner=f'{self.worker}:{env}';assert self.db.execute('SELECT cell FROM reservations WHERE owner=?',(owner,)).fetchone()==(cell,)
                self.db.execute('UPDATE cells SET frames=frames+?,failures=failures+? WHERE id=?',(frames,int(failed),cell));g,_=decode(cell);self.db.execute('UPDATE gait_counts SET frames=frames+? WHERE gait=?',(frames,g))
            self.db.execute('COMMIT')
        except Exception:self.db.execute('ROLLBACK');raise
    def snapshot(self):
        return {'visited_grids':self.db.execute('SELECT COUNT(*) FROM cells').fetchone()[0],'accepted_grids':self.db.execute('SELECT COUNT(*) FROM cells WHERE frames>0').fetchone()[0],'reserved_grids':self.db.execute('SELECT COUNT(*) FROM reservations').fetchone()[0],'gait_frames':dict(self.db.execute('SELECT gait,frames FROM gait_counts'))}
    def close(self):
        self.db.execute('DELETE FROM reservations WHERE substr(owner,1,?)=?',(len(self.worker)+1,self.worker+':'));self.db.execute('DELETE FROM workers WHERE name=?',(self.worker,));self.db.close()
