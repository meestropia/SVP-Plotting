import os
import glob
import warnings
import tkinter as tk
from tkinter import filedialog, messagebox
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import numpy as np


class SVPPlotterApp:
    def __init__(self, root):
        self.root = root
        self.root.title("SVP Plotter v11 - LCDR M.E. ESTROPIA")
        self.root.geometry("1300x800")

        self.folder_path_var = tk.StringVar()
        self.title_var = tk.StringVar()
        self.legend_var = tk.BooleanVar(value=True)

        self.profile_lines = {}
        self.file_names = []
        self.mean_line = None

        self.create_widgets()

    def create_widgets(self):
        control_frame = tk.Frame(self.root, padx=10, pady=10)
        control_frame.pack(side=tk.TOP, fill=tk.X)

        tk.Label(control_frame, text="Plot Title:").grid(row=0, column=0, sticky="w", pady=2)
        tk.Entry(control_frame, textvariable=self.title_var, width=50).grid(row=0, column=1, sticky="w", pady=2)

        tk.Label(control_frame, text="SVP Folder:").grid(row=1, column=0, sticky="w", pady=2)
        tk.Entry(control_frame, textvariable=self.folder_path_var, width=50, state="readonly").grid(row=1, column=1,
                                                                                                    sticky="w", pady=2)
        tk.Button(control_frame, text="Browse...", command=self.browse_folder).grid(row=1, column=2, padx=5, pady=2)

        tk.Checkbutton(control_frame, text="Display Individual Profiles Legend", variable=self.legend_var).grid(row=2,
                                                                                                                column=1,
                                                                                                                sticky="w",
                                                                                                                pady=2)

        tk.Button(control_frame, text="Generate Plot", command=self.generate_plot, bg="#4CAF50", fg="white",
                  font=("Arial", 10, "bold"), width=15).grid(row=3, column=1, pady=10, sticky="w")

        self.plot_frame = tk.Frame(self.root)
        self.plot_frame.pack(side=tk.BOTTOM, fill=tk.BOTH, expand=True)

        self.fig, (self.ax, self.ax_std) = plt.subplots(1, 2, figsize=(12, 6), sharey=True,
                                                        gridspec_kw={'width_ratios': [3, 1]})
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.plot_frame)

        self.toolbar = NavigationToolbar2Tk(self.canvas, self.plot_frame)
        self.toolbar.update()
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        self.annot = self.ax.annotate("", xy=(0, 0), xytext=(15, 15), textcoords="offset points",
                                      bbox=dict(boxstyle="round,pad=0.4", fc="yellow", alpha=0.9),
                                      arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0"),
                                      fontweight='bold', zorder=10)
        self.annot.set_visible(False)

        self.fig.canvas.mpl_connect('button_press_event', self.on_click)

    def browse_folder(self):
        folder_selected = filedialog.askdirectory(title="Select Folder containing .vel files")
        if folder_selected:
            self.folder_path_var.set(folder_selected)

    def generate_plot(self):
        folder_path = self.folder_path_var.get()
        titleofPlot = self.title_var.get()
        show_legend = self.legend_var.get()

        if not folder_path:
            messagebox.showerror("Error", "Please browse and select a folder first.")
            return

        vel_files = glob.glob(os.path.join(folder_path, "*.vel"))
        if not vel_files:
            messagebox.showerror("Error", f"No .vel files found in the selected directory:\n{folder_path}")
            return

        self.ax.clear()
        self.ax_std.clear()
        self.profile_lines.clear()
        self.file_names.clear()
        self.mean_line = None

        all_depths = []
        all_svs = []
        processed_count = 0

        file_handles = []

        for file in vel_files:
            depth = []
            sv = []
            try:
                with open(file, 'rt') as fd:
                    for line in fd:
                        line = line.strip()
                        if not line or 'FTP' in line:
                            continue
                        depth_sv = line.split()
                        if len(depth_sv) >= 2:
                            depth.append(float(depth_sv[0]))
                            sv.append(float(depth_sv[1]))

                if not depth:
                    continue

                d_arr = np.array(depth)
                s_arr = np.array(sv)

                all_depths.append(d_arr)
                all_svs.append(s_arr)

                filename = os.path.basename(file)
                line_obj, = self.ax.plot(s_arr, d_arr, alpha=0.4, linewidth=1)

                self.profile_lines[line_obj] = line_obj.get_color()

                file_handles.append(line_obj)
                self.file_names.append(filename)

                processed_count += 1

            except Exception as e:
                print(f"Could not process {os.path.basename(file)}. Error: {e}")

        if processed_count == 0:
            messagebox.showerror("Error", "Found .vel files, but could not read valid data from them.")
            return

        if all_depths:
            min_depth = min([d.min() for d in all_depths])
            max_depth = max([d.max() for d in all_depths])
            common_depths = np.linspace(min_depth, max_depth, 1000)
            interpolated_svs = []

            for d, s in zip(all_depths, all_svs):
                sort_idx = np.argsort(d)
                d_sorted = d[sort_idx]
                s_sorted = s[sort_idx]
                s_interp = np.interp(common_depths, d_sorted, s_sorted, left=np.nan, right=np.nan)
                interpolated_svs.append(s_interp)

            sv_matrix = np.array(interpolated_svs)

            valid_counts = np.sum(~np.isnan(sv_matrix), axis=0)
            sv_matrix[:, valid_counts < 2] = np.nan

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                mean_sv = np.nanmean(sv_matrix, axis=0)
                std_sv = np.nanstd(sv_matrix, axis=0)
                global_std = np.nanstd(sv_matrix)

                # New calculations for the global data box
                global_min_sv = np.nanmin(sv_matrix)
                global_mean_sv = np.nanmean(sv_matrix)
                global_max_sv = np.nanmax(sv_matrix)

            self.mean_line, = self.ax.plot(mean_sv, common_depths, color='black', linewidth=3, linestyle='--', zorder=5)

            self.ax_std.plot(std_sv, common_depths, color='red', linewidth=2, label="Std by Depth")

            if not np.isnan(global_std):
                self.ax_std.axvline(global_std, color='blue', linestyle=':', linewidth=2,
                                    label=f"Global Std: {global_std:.2f} m/s")

                # Create the formatted text box with Global Min, Mean, and Max SV
                stats_text = (f"Global Data Stats:\n"
                              f"Max: {global_max_sv:.2f} m/s\n"
                              f"Mean: {global_mean_sv:.2f} m/s\n"
                              f"Min: {global_min_sv:.2f} m/s")

                # Place the text box in the top left corner (0.05, 0.95) of the second plot
                self.ax_std.text(0.05, 0.95, stats_text, transform=self.ax_std.transAxes,
                                 fontsize=9, verticalalignment='top',
                                 bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.9, edgecolor='gray'))
            else:
                self.ax_std.axvline(0, color='blue', linestyle=':', linewidth=2, label="Global Std: N/A")

        self.ax.invert_yaxis()

        main_title = titleofPlot if titleofPlot else "Sound Velocity Profiles"
        self.ax.set_title(f"{main_title}\n", fontsize=12)
        self.ax.set_xlabel("Sound Speed (m/s)", fontweight='bold')
        self.ax.set_ylabel("Depth (m)", fontweight='bold')
        self.ax.grid(True, linestyle='--', alpha=0.7)

        self.ax_std.set_title("Standard Deviation", fontsize=12)
        self.ax_std.set_xlabel("Std Dev (m/s)", fontweight='bold')
        self.ax_std.grid(True, linestyle='--', alpha=0.7)

        if self.mean_line:
            self.ax.legend([self.mean_line], ['Mean Average'], loc="upper left", title="Average Profile")

        std_legend = self.ax_std.legend(loc="lower right", title="Deviations")

        if show_legend and file_handles:
            profile_legend = self.ax_std.legend(file_handles, self.file_names,
                                                loc="center left", bbox_to_anchor=(1.05, 0.5),
                                                title="Individual Profiles")
            self.ax_std.add_artist(std_legend)

        if show_legend and file_handles:
            self.fig.subplots_adjust(left=0.08, right=0.75, top=0.9, bottom=0.1, wspace=0.1)
        else:
            self.fig.subplots_adjust(left=0.08, right=0.95, top=0.9, bottom=0.1, wspace=0.1)

        self.annot = self.ax.annotate("", xy=(0, 0), xytext=(15, 15), textcoords="offset points",
                                      bbox=dict(boxstyle="round,pad=0.4", fc="yellow", alpha=0.9),
                                      arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0"),
                                      fontweight='bold', zorder=10)
        self.annot.set_visible(False)
        self.canvas.draw()

    def on_click(self, event):
        if event.inaxes != self.ax:
            return
        if self.toolbar.mode != '':
            return

        min_dist = float('inf')
        closest_line = None
        closest_x, closest_y = None, None

        click_pixel = np.array([event.x, event.y])

        for line, original_color in self.profile_lines.items():
            xdata, ydata = line.get_data()
            if len(xdata) == 0: continue

            xy_pixels = self.ax.transData.transform(np.c_[xdata, ydata])
            dists = np.linalg.norm(xy_pixels - click_pixel, axis=1)
            idx = np.argmin(dists)

            if dists[idx] < min_dist:
                min_dist = dists[idx]
                closest_line = line
                closest_x = xdata[idx]
                closest_y = ydata[idx]

        if min_dist < 20 and closest_line is not None:
            line_index = list(self.profile_lines.keys()).index(closest_line)
            filename = self.file_names[line_index]

            for l, original_color in self.profile_lines.items():
                l.set_alpha(0.4)
                l.set_linewidth(1)
                l.set_color(original_color)
                l.set_zorder(1)

            if self.mean_line:
                self.mean_line.set_color('black')
                self.mean_line.set_linewidth(3)
                self.mean_line.set_zorder(5)

            closest_line.set_alpha(1.0)
            closest_line.set_linewidth(3)
            closest_line.set_color('red')
            closest_line.set_zorder(4)

            self.annot.xy = (closest_x, closest_y)
            self.annot.set_text(f"File: {filename}\nSV: {closest_x:.2f} m/s\nDepth: {closest_y:.2f} m")
            self.annot.set_visible(True)
            self.canvas.draw_idle()

        else:
            self.annot.set_visible(False)
            for l, original_color in self.profile_lines.items():
                l.set_alpha(0.4)
                l.set_linewidth(1)
                l.set_color(original_color)
                l.set_zorder(1)
            self.canvas.draw_idle()


if __name__ == "__main__":
    root = tk.Tk()
    app = SVPPlotterApp(root)
    root.mainloop()