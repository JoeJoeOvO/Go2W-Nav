"""Run in cmd_grid. Reuse the saved common t-SNE for each cohort."""
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from plot_grid import plt, np, NAMES, COLORS

OUT = Path('coverage')
GAP = .0125  # fraction of one side of the displayed square
MUTED = '#4d647b'


def representatives(p):
    """Farthest-first traversal until all data lie within GAP of a retained sample."""
    picked = []
    distances = np.full(len(p), np.inf)
    i = np.argmax(p[:, 0])
    for _ in range(len(p)):
        picked.append(i)
        np.minimum(distances, cdist(p, p[i:i+1]).ravel(), out=distances)
        i = np.argmax(distances)
        if distances[i] <= GAP:
            break
    tree = cKDTree(p[picked])
    assert tree.query(p, k=1)[0].max() <= GAP + 1e-12
    assert tree.query(p[picked], k=2)[0][:, 1].min() >= GAP - 1e-12
    return picked


def draw(key, caption):
    with np.load(key + '_tsne.npz') as z:
        xy = z['xy'].astype(float)
    with np.load(key + '_samples.npz') as z:
        labels, cmd = z['records'][:, 4:6].astype(int).T
    assert xy.shape == (18000, 2) and np.isfinite(xy).all()
    assert np.all(np.bincount(125 * labels + cmd, minlength=750) == 24)
    center = (xy.max(0) + xy.min(0)) * .5
    side = np.ptp(xy, axis=0).max() * 1.06
    box = center[:, None] + np.array([-.5, .5]) * side
    raw = [np.flatnonzero(labels == j) for j in range(6)]
    thin = [ix[representatives(xy[ix] / side)] for ix in raw]
    keep = np.zeros(len(labels), dtype=bool)
    keep[np.concatenate(thin)] = True
    print(key, list(map(len, thin)), 'from', list(map(len, raw)))
    np.savez_compressed(OUT / (key + '_indices.npz'), keep=keep, gap=GAP, bounds=box)

    def panel(fig, j, reduced, x, y, size):
        w, h = fig.get_size_inches()
        ax = fig.add_axes([x/w, y/h, size/w, size/h])
        ix = (thin if reduced else raw)[j]
        assert (labels[ix] == j).all()
        dots = ax.scatter(*xy[ix].T, s=(size * (.735 if reduced else .69))**2,
                          color=COLORS[j], alpha=.90 if reduced else .43, linewidths=0)
        assert np.array_equal(dots.get_offsets(), xy[ix])
        ax.set(xlim=box[0], ylim=box[1], aspect='equal', xticks=[], yticks=[])
        for spine in ax.spines.values():
            spine.set_linewidth(.7)

    def label(fig, x, y, txt, fs, color='#162e47', bold=False, ha='left'):
        w, h = fig.get_size_inches()
        fig.text(x/w, y/h, txt, ha=ha, va='center', fontsize=fs,
                 color=color, weight='bold' if bold else 'normal')

    def save(fig, suffix):
        fig.savefig(OUT / f'{key}_{suffix}.png', dpi=180, facecolor='white')
        plt.close(fig)

    fig = plt.figure(figsize=(16.4, 7.1))
    label(fig, .26, 6.72, 'Go2    /    单帧 Action 的覆盖范围与使用偏好', 20, bold=True)
    label(fig, .27, 6.28, f'{caption}    ·    六类地形共用一张 t-SNE 图    ·    每类 125 组速度指令，每组 24 帧', 12, MUTED)
    for j in range(6):
        x = 1.56 + j * 2.45
        label(fig, x + 1.165, 5.83, NAMES[j], 14, COLORS[j], True, 'center')
        panel(fig, j, True, x, 3.25, 2.33)
        panel(fig, j, False, x, .72, 2.33)
    for y, title, note in [(4.43, '覆盖范围', '按间距选点'), (1.90, '使用偏好', '全部 3,000 帧')]:
        label(fig, .78, y + .12, title, 14, bold=True, ha='center')
        label(fig, .78, y - .18, note, 10.5, MUTED, ha='center')
    label(fig, 1.56, .34, '上排只从原始点中选取代表点，保留稀疏区域。下排叠加全部采样点，同一列中颜色越深，落在该处的样本越多。', 11, MUTED)
    save(fig, 'compare')

    for reduced in (True, False):
        fig = plt.figure(figsize=(13, 9.95))
        title = '覆盖范围' if reduced else '使用偏好'
        legend = '仅显示按间距选出的原始点' if reduced else '保留全部样本，每类 3,000 帧'
        label(fig, .42, 9.52, 'Go2    /    单帧 Action 的' + title, 20, bold=True)
        label(fig, .43, 9.05, f'{caption}    ·    125 组相同速度指令    ·    {legend}    ·    共用 t-SNE 坐标', 12, MUTED)
        for j in range(6):
            x, y = .39 + 4.16 * (j % 3), 4.68 - 4.27 * (j // 3)
            label(fig, x+1.88, y+3.97, NAMES[j], 14, COLORS[j], True, 'center')
            panel(fig, j, reduced, x, y, 3.76)
        save(fig, 'range' if reduced else 'preference')


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    draw('direct', '从地块中心起步，持续执行目标指令')
    draw('ring', '进入地块环带后切换至目标指令')
