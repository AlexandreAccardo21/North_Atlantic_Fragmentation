# --- repository paths: locate config.py (repository root) and import its path variables ---
import os as _os, sys as _sys
_d = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d, 'config.py')):
    _d = _os.path.dirname(_d)
_sys.path.insert(0, _d)
from config import *  # noqa: E402,F401,F403
# -------------------------------------------------------------------------------------------
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import matplotlib.ticker as ticker
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
pd.options.mode.chained_assignment = None
pd.set_option('display.max_columns', None)


def plot_bbp_signal_processing(df, size, l, w, pad, spine_linewidth, save_path=None):
    """
    Plot main BBP profile with an internal inset zoom (800-900 m)
    
    df must contain columns:
        'BBP700', 'filtered', 'bbsr', 'bbr', 'bbs', 'Pressure [dbar]'
    """
    df = df.sort_values(by='Pressure [dbar]')

    # Figure setup
    fig, ax_main = plt.subplots(figsize=(12, 14))

    # ─── MAIN SUBPLOT ────────────────────────────────────────────────────────
    # Black line: Total bbp at native resolution
    linewidth = 2
    ax_main.plot(df['BBP700']/1e-3, df['Pressure [dbar]'], linewidth=linewidth, color='black', 
                 label='Total $bb_p$ (Native res.)', zorder=3)

    # Red line: bbsr (Sum of refractory and small labile particles) - UNCOMMENTED
    ax_main.plot(df['bbsr']/1e-3, df['Pressure [dbar]'], linewidth=linewidth, color='red', 
                 label='$bb_{sr}$ (Refractory + Small labile)', zorder=4)

    # Blue line: Deep blanks bbr
    ax_main.plot(df['bbr']/1e-3, df['Pressure [dbar]'], linewidth=linewidth, color='blue', 
                 label='$bb_r$ (Deep blank)', zorder=5)

    ax_main.fill_betweenx(df['Pressure [dbar]'], 0, df['bbr']/1e-3,
                          color='blue', alpha=0.3, label='Refractory background', zorder=1)

    # Shaded pink between red and blue: bbs (Small labile particle contribution)
    ax_main.fill_betweenx(df['Pressure [dbar]'], df['bbr']/1e-3, df['bbsr']/1e-3,
                          color='pink', alpha=0.7, label='$bb_s$ (Small labile contribution)')

    # Formatting Main Plot
    ax_main.set_ylabel('Depth (m)', fontsize=size, labelpad=pad)
    ax_main.set_xlabel(r"$BBP$ (m$^{-1}$) × 10$^{3}$", fontsize=size, labelpad=pad)

    ax_main.invert_yaxis()

    ax_main.tick_params(labelsize=size, pad=pad, length=l, width=w)

    ax_main.grid(True, linestyle='--', linewidth=1, alpha=0.5)
    # ax_main.legend(loc='upper right', fontsize=9)

    wmo = df['WMO'].iloc[0]
    date_value = df['date'].iloc[0]
    # ax_main.set_title(f'WMO: {wmo} ; Date: {date_value}', fontweight='bold', pad=10)

    # ─── INSET SUBPLOT (Zoom 800-900 m) ──────────────────────────────────────
    # Positioned cleanly INSIDE the lower right quadrant of the main frame
    ax_inset = inset_axes(ax_main, 
                          width="50%", 
                          height="40%", 
                          loc="lower right", 
                          borderpad=5)  # Padding from the main plot spines

    zoom_df = df[(df['Pressure [dbar]'] >= 800) & (df['Pressure [dbar]'] <= 900)]

    # Inset Lines
    ax_inset.plot(zoom_df['BBP700']/1e-3, zoom_df['Pressure [dbar]'], color='black', linewidth=linewidth)
    ax_inset.plot(zoom_df['filtered']/1e-3, zoom_df['Pressure [dbar]'], color='yellow', linewidth=linewidth)
    ax_inset.plot(zoom_df['bbsr']/1e-3, zoom_df['Pressure [dbar]'], color='red', linewidth=linewidth)
    ax_inset.plot(zoom_df['bbr']/1e-3, zoom_df['Pressure [dbar]'], color='blue', linewidth=linewidth)

    ax_inset.fill_betweenx(zoom_df['Pressure [dbar]'], 0, zoom_df['bbr']/1e-3, 
                           color='blue', alpha=0.3, label='Refractory background', zorder=1)

    # Shaded pink in inset: Deep spike blank (difference between red and yellow)
    ax_inset.fill_betweenx(zoom_df['Pressure [dbar]'], zoom_df['bbr']/1e-3, zoom_df['bbsr']/1e-3, 
                           color='pink', alpha=0.7)

    
    # Formatting Inset Plot
    ax_inset.invert_yaxis()
    ax_inset.grid(True, linestyle='--', linewidth=1, alpha=0.5)
    # ax_inset.set_xlabel(r"$\mathrm{BBP}$ (m$^{-1}$)", fontsize=size/2, labelpad=pad/2)
    # ax_inset.set_ylabel('Depth (m)', fontsize=size/2, labelpad=pad/2)
    ax_inset.tick_params(labelsize=size/2, pad=pad/2, length=l/2, width=w/2)
    ax_inset.xaxis.set_major_locator(ticker.MultipleLocator(0.4))
    ax_inset.yaxis.set_major_locator(ticker.MultipleLocator(50))

    for spine in ax_inset.spines.values():
        spine.set_linewidth(spine_linewidth/1.5)
        spine.set_edgecolor("black")

    for spine in ax_main.spines.values():
        spine.set_linewidth(spine_linewidth)
        spine.set_edgecolor("black")

    # ─── DEFINE GLOBAL LEGEND HANDLES ────────────────────────────────────────
    # Lines
    h_bbp = mlines.Line2D([], [], color='black', lw=linewidth, label='Total $BBP$')
    h_filter = mlines.Line2D([], [], color='yellow', lw=linewidth, label='Low-pass filter (Spike removal)')
    h_bbsr = mlines.Line2D([], [], color='red', lw=linewidth, label='$bbrs$ ($bbr$ + $bbs$)')  # (Refractory + Small labile)
    # h_bbr = mlines.Line2D([], [], color='blue', lw=1.5, label='$bbr$')  # (Deep blank)

    # Patches for shaded areas
    h_bbs_shade = mpatches.Patch(color='pink', alpha=0.7,
                                 label='$bbs$', linewidth=linewidth)  # (Small labile contribution / Spike blank)
    h_ref_shade = mpatches.Patch(
        facecolor=(0.0, 0.0, 1.0, 0.3),  # Translucent blue fill (Alpha = 0.3)
        edgecolor=(0.0, 0.0, 1.0, 1.0),  # Solid blue border (Alpha = 1.0)
        linewidth=linewidth,                   # Distinct border thickness
        label='$bbr$'
    )

    # Combine all handles into a clean sequence
    legend_handles = [h_bbp, h_filter, h_bbs_shade, h_ref_shade, h_bbsr]

    # Create one master global legend placed at the very top of the canvas
    legend_size = 15
    fig.legend(
        handles=legend_handles,
        # loc='upper right',
        bbox_to_anchor=(0.825, 0.65),  # Position centered at the top of the canvas framework
        ncol=1,                      # Organized in 2 columns to keep it compact
        fontsize=legend_size,
        frameon=True,
        edgecolor='black',
        facecolor='white',
        fancybox=True,
        framealpha=1,
        columnspacing=2.0,
        handlelength=1.5,
        handletextpad=0.8,
        borderpad=0.9,
        labelspacing=0.8
    )

    # Save and Show management
    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    plt.show()


# Import bbp data from one float
bbp_data = pd.read_csv(f'{FLOAT}/bbp_example_WMO_4903739_2023-07-01.csv')

# Select one representative profile
prof_bbp_data = bbp_data[bbp_data['date'] == '2023-07-01']

# Convert date column to proper date format
prof_bbp_data['date'] = pd.to_datetime(prof_bbp_data['date'])

# Plot BBP signal processing for this profile

# Label settings
size = 30
l, w, pad = 10, 2, 10
spine_linewidth = 2

plot_bbp_signal_processing(df=prof_bbp_data, size=size, l=l, w=w, pad=pad, spine_linewidth=spine_linewidth, save_path=f'{FIG_SUPP}/Figure_S2.png')