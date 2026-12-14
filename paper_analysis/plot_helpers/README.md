# plot_helpers: shared helpers of the paper figures

Part of `paper_analysis` (not of the installable package). `figure_style.py` holds the style and page helpers that the figure scripts share: Illustrator-editable PDFs (Arial, TrueType text, no clips, transparent, exact sizes in points). The Arial files are read from `package/twinfer/plotting/assets/fonts`. Needs the repository root on `PYTHONPATH` (set by `env.sh`).

```python
import matplotlib
matplotlib.use("Agg")                                          # draw to files only
from paper_analysis.plot_helpers import figure_style as fs

fs.illustrator_style({"font.size": 8, "axes.labelsize": 8})    # registers Arial, fonttype 42, cm math, + your sizes
...
fs.save_fixed_width(fig, ax, "panel.pdf", width_pt=100, min_font_pt=6)
```

| Function | Does |
|---|---|
| `register_arial(files)`, `illustrator_style(rc, fonts)` | Make the shipped Arial known to matplotlib; set the settings of an editable PDF (`CORE_RC`) plus the sizes of the figure. |
| `content_box(fig)`, `pdf_width(fig)` | Crop box that includes the axis labels (+1.5 pt above and below); width in points of the PDF that would be written. |
| `save_checked(fig, path, min_font_pt)` | Save cropped to the content; stops if a text is smaller than `min_font_pt`. |
| `save_fixed_width(fig, ax, path, width_pt, min_font_pt, ...)` | Resize one panel until its PDF is exactly `width_pt` wide; optional legend placed 3 pt under the panel. |
| `save_box_plot(fig, ax, path, total_w, axes_h)` | Same for a box-plot panel (axes height fixed, PDF width exact). |
| `save_legend_row(handles, path, width_in, height_in, ncol)` | A legend as its own one-row PDF. |
| `unit_square`, `clear_of_diagonal` | 0-1 panel with open top / right; stop if a text crosses the diagonal. |
| `style_box_axes`, `paper_box`, `direction_legend` | Row of unfilled box plots: axes, one box in one colour, one-row legend (solid = first direction, dashed = second). |

Each function has a docstring with its parameters. A figure made with these helpers is byte-identical to the one made with the copies they replaced.
