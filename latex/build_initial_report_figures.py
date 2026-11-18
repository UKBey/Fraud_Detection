"""Generate the two vector diagrams used by the introductory submission."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

IMAGES = Path(__file__).resolve().parent/'images'


def canvas(height):
    fig, ax = plt.subplots(figsize=(7, height))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis('off')
    return fig, ax


def box(ax, x, y, width, height, text, shaded=False, size=10):
    ax.add_patch(FancyBboxPatch((x, y), width, height,
        boxstyle='round,pad=0.008,rounding_size=0.01', linewidth=.9,
        facecolor='#edf1f5' if shaded else 'white', edgecolor='#3c4856'))
    ax.text(x+width/2, y+height/2, text, ha='center', va='center',
            fontsize=size, color='#202936', linespacing=1.45)


def arrow(ax, start, end):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle='-|>',
        mutation_scale=12, linewidth=1, color='#465466'))


def main():
    IMAGES.mkdir(exist_ok=True)
    fig, ax = canvas(3.1)
    box(ax, .02, .84, .96, .13,
        'Three data sources: PAYSim | IEEE-CIS | Elliptic', True, 10.5)
    box(ax, .02, .48, .28, .25,
        'Dataset adapters\nFive study settings\nTemporal partitions')
    box(ax, .36, .48, .28, .25,
        'Common catalog\n13 methods\nTabular / graph / risk')
    box(ax, .70, .48, .28, .25,
        'Stored predictions\nTransaction identities\nScores and thresholds')
    box(ax, .34, .08, .64, .23,
        'Dashboard comparisons\nDated runs, logs and model combinations', True, 10.5)
    arrow(ax, (.16, .83), (.16, .74))
    arrow(ax, (.31, .605), (.35, .605))
    arrow(ax, (.65, .605), (.69, .605))
    arrow(ax, (.84, .47), (.84, .32))
    fig.savefig(IMAGES/'initial_comparison_workflow.pdf')
    plt.close(fig)

    fig, ax = canvas(4.5)
    box(ax, .02, .86, .96, .11,
        'Training period\nFit base parameters and learned preprocessing', True, 10)
    box(ax, .02, .61, .96, .18,
        'ENTIRE validation period\nBase checkpoint selection (where used) and learned base thresholds\nThe ranking block has already influenced base-model selection', True, 9.5)
    box(ax, .02, .29, .46, .20,
        'First ~50% of validation\nEnsemble calibration\nand meta-model fitting', True)
    box(ax, .51, .29, .22, .20,
        'Next ~25%\nSoft / stacking\nthreshold')
    box(ax, .76, .29, .22, .20,
        'Last ~25%\nRanking\nAP then F1')
    box(ax, .02, .03, .96, .14,
        'Freeze top 10 combinations; score the later test period\nDevelopment-stage holdout: previously inspected', True, 10)
    arrow(ax, (.50, .85), (.50, .80))
    for x in (.25, .62, .87):
        ax.add_patch(FancyArrowPatch((x, .60), (x, .50), arrowstyle='-|>',
            mutation_scale=12, linewidth=1, linestyle='--', color='#465466'))
    arrow(ax, (.49, .39), (.50, .39))
    arrow(ax, (.74, .39), (.75, .39))
    arrow(ax, (.87, .28), (.87, .18))
    fig.savefig(IMAGES/'initial_temporal_protocol.pdf')
    plt.close(fig)


if __name__ == '__main__':
    main()
