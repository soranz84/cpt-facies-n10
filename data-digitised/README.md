# Digitised Robertson (1990) SBTn chart

`robertson1990_zones.npz` holds the nine zones of the normalised soil behaviour type chart
of Robertson (1990) as a label raster (`zone`, values 1-9, 893 x 845 cells).

- Columns span log10 F_r from -1 to 1 (F_r 0.1-10 %), left to right.
- Rows span log10 Q_tn from 3 to 0 (Q_tn 1000-1), top to bottom.

Source: Fig. 2 of Robertson, P.K., 2016. Cone penetration test (CPT)-based soil behaviour
type (SBT) classification system - an update. Canadian Geotechnical Journal 53(12),
1910-1927, doi:10.1139/cgj-2016-0044 (author copy at cpt-robertson.com), which reproduces
the Robertson (1990) chart. No equations exist for the boundaries of zones 1, 8 and 9
(Robertson 2016 shows the 1990 boundaries only as drawn lines), so the chart was
digitised.

Method (2026-12-23): the figure was extracted from the PDF as a 1500 x 1080 raster. The
plot frame was located at pixel columns 143 (F_r = 0.1) and 987 (F_r = 10) and rows 20
(Q_tn = 1000) and 912 (Q_tn = 1). The grid lines at F_r = 1 and Q_tn = 10 fall within one
pixel of their expected positions. The solid black boundary lines were isolated as the
single large connected set of dark pixels; dashed lines, text and the I_c = 2.6 label
were excluded. Each zone was flood-filled from a seed at its printed number, and the
remaining pixels were assigned to the nearest zone. An overlay of the result on the
source figure matched every line.

Resolution: one cell is about 0.0024 log10 units in F_r and 0.0034 in Q_tn, finer than
the line width of the printed figure (about 3 cells). Treat the boundaries as accurate to
the drawing, not as exact.
