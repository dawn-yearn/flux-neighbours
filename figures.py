"""Rebuild the overview and the packet diagnostics. All coordinates are analytic."""
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Polygon
import numpy as np
from neighbours import A, BITS, PAIRS, masks, constants, sharp_flux, field

OUT = Path(__file__).resolve().parent/"figures"
INK, MUTED, LINE = "#122d40", "#456072", "#aec1ca"
TEAL, WARM, PALE = "#00796e", "#c45121", "#ecf2f4"
mpl.rcParams.update({"font.family":"DejaVu Sans", "font.size":10, "text.color":INK,
                     "axes.labelcolor":INK, "xtick.color":MUTED, "ytick.color":MUTED,
                     "axes.spines.top":False, "axes.spines.right":False,
                     "axes.edgecolor":LINE, "pdf.fonttype":42, "axes.titleweight":"bold"})


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT/(name+".png"), dpi=205, facecolor="white")
    fig.savefig(OUT/(name+".pdf"), metadata={"CreationDate":None, "ModDate":None})
    plt.close(fig)


def cube(ax, name, mask, color):
    ax.set_aspect("equal")
    xy = BITS @ np.array([[1,-.27], [.62,.46], [0,1.02]])
    ids = np.flatnonzero(mask)
    if name == "Face":
        ax.add_patch(Polygon(xy[ids[[0,1,3,2]]], closed=True, fc=color, alpha=.12))
    for i, j in zip(*np.where(PAIRS[0])):
        hot = mask[i] and mask[j]
        ax.plot(*xy[[i,j]].T, lw=3.1 if hot else 1.4, color=color if hot else LINE,
                zorder=3 if hot else 1, ls="--" if i == 2 or j == 2 else "-")
    if name == "Parity":
        for i, j in zip(*np.where(PAIRS[1])):
            if mask[i] and mask[j]:
                ax.plot(*xy[[i,j]].T, lw=1.25, c=color, alpha=.6, ls=(0, (2, 2)))
    for show in (False, True):
        ax.scatter(*xy[mask == show].T, s=168 if show else 90,
                   color=color if show else "white", zorder=4,
                   edgecolors="white" if show else LINE, linewidth=1.6)
    ax.set(xlim=(-.2,1.82), ylim=(-.43,1.64))
    ax.axis("off")


def overview():
    fig = plt.figure(figsize=(10.9,3.5))
    for j, (name, m, color, n) in enumerate([("Face",masks("face")[-1],TEAL,4),
                                             ("Parity",masks("parity")[0],WARM,0)]):
        left = .015+.275*j
        cube(fig.add_axes([left,.167,.247,.66]), name, m, color)
        fig.text(left+.123, .875, name, ha="center", weight="bold", size=14)
        fig.text(left+.123, .077, f"{n} active neighbour pairs", ha="center",
                 color=color, weight="bold", size=11)
    ax = fig.add_axes([.626,.25,.344,.53])
    x = np.linspace(-.5,1.5,501)
    y = sharp_flux(np.column_stack([x,0*x,0*x]))/constants()[1]
    ax.axhline(0, lw=1, color=LINE)
    ax.axhline(1, lw=1, ls=":", color=MUTED)
    ax.plot(x,y,c=TEAL,lw=3.5)
    ax.plot(x,y,c=WARM,lw=2.3,ls=(0,(3,3)))
    ax.set(xlim=(-.5,1.5), ylim=(-.65,2.65), xticks=[-.5,0,.5,1,1.5],
           yticks=[0,1,2], ylabel=r"$\Pi\,/\,\langle\Pi\rangle$")
    ax.set_xlabel("Body coordinate  "+r"$x$", labelpad=4)
    fig.text(.791,.875,"Identical sharp-filter flux",ha="center",weight="bold",size=13)
    save(fig,"overview")


def diagnostics():
    fig = plt.figure(figsize=(10.9,3.65))
    x = np.linspace(-1,1,161)
    X,Y = np.meshgrid(x,x)
    pts = A*np.stack([X,Y,np.full_like(X,.35)],-1)
    _,_,w,q = field(pts,masks("parity")[0])
    cmap = LinearSegmentedColormap.from_list("signed",["#194980","#eff5f6","#b93827"])
    ax = fig.add_axes([.05,.19,.224,.665])
    speed = np.linalg.norm(w,axis=-1)
    ax.streamplot(x,x,w[:,:,0],w[:,:,1], density=.78, color=TEAL,
                  linewidth=.35+1.6*speed/speed.max(), arrowsize=.84)
    ax.set(xlim=(-1,1),ylim=(-1,1),xticks=[-1,0,1],yticks=[-1,0,1],xlabel="X",ylabel="Y")
    ax.set_aspect("equal")
    ax.set_title("Residual velocity",pad=10)
    ax = fig.add_axes([.321,.19,.224,.665])
    im=ax.imshow(q/abs(q).max(),origin="lower",extent=(-1,1,-1,1),cmap=cmap,vmin=-1,vmax=1)
    ax.set(xticks=[-1,0,1],yticks=[-1,0,1],xlabel="X")
    ax.set_title("Local production",pad=10)
    fig.colorbar(im,cax=fig.add_axes([.553,.23,.012,.585]),ticks=[-1,0,1])
    ax = fig.add_axes([.677,.24,.30,.57])
    ax.axvspan(.8,1.2,color="#def1e8")
    d = 2*A*np.sqrt(3)
    for j, (center,c,label) in enumerate([(0,MUTED,"Same"),(1,TEAL,"Face"),
                                             (np.sqrt(2),WARM,"Edge"),(np.sqrt(3),INK,"Corner")]):
        ax.plot([max(0,center-d),center+d],[3-j]*2,lw=8,solid_capstyle="butt",color=c)
        ax.text(center if j else .02,3.25-j,label,ha="center" if j else "left",size=9.5)
    ax.set(xlim=(0,2),ylim=(-.6,3.98),xticks=[0,.4,.8,1.2,1.6,2],yticks=[],
           xlabel=r"Separation  $|r|$")
    ax.spines["left"].set_visible(False)
    fig.text(.822,.895,"Which pairs enter the shell?",ha="center",weight="bold",size=12)
    save(fig,"diagnostics")


if __name__ == "__main__":
    overview()
    diagnostics()
