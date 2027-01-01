# The earlier fMRI tab and where its functions are now

brkraw-fmri holds two user interfaces: the earlier tab (`src/brkraw_fmri/viewer.py`) and the new
window (`src/brkraw_fmri/window*.py`). This page lists what a user can do or see in the earlier
tab, and where each of these things is now. It was made by reading the code of both, of the
command line (`src/brkraw_fmri/cli.py`) and of brkraw-viewer 0.6.1rc2 (commit 6e009ce), not by
running them.

The entry point group `brkraw.viewer.hook` in `pyproject.toml` names the new window
(`brkraw_fmri.window:hook`, a `FmriWindowHook`). The earlier tab is not registered any more.

## Numbers

- Functions in the table: 192
- MISSING: 5

MISSING means: not in the new window, not in brkraw-viewer and not on the command line. These are:

- Results of an earlier session offered again as "(cached)"; a cached brain mask taken instead of a new niseg run
- Text in the status line: whether a result was written to the cache, read from it, or not written and why
- Text in the status line: the results are discarded, or a running one is dropped, because another image was chosen
- Files of the motion corrected series in the cache folder
- Text in the status line: how many maps were computed, and how many are shown

## Table

"Where in viewer.py" names the function, or the method of `FmriController`, that does the work. The
buttons and fields themselves are made in `FmriViewerHook.build_tab`. Values in brackets are the
defaults of the earlier tab. Steps are the numbered parts of the new window. An empty remark means
that no difference in behavior was found in the code.

| Function | Where in viewer.py | Where now | Remark |
| --- | --- | --- | --- |
| **Top and bottom of the tab** | | | |
| Volume TR (s), typed; every run is refused without it | `build_tab`, `need_tr` | Scan & events, "Volume TR": `_scan_body`, `set_tr` | Now filled from the scan; an emptied field returns to that value. |
| Text "header: X s" beside the TR | `header_tr` | Scan & events, text beside the field: `tr_field` | Now says where the value is from: the scan, typed, or not known. |
| "Use": take the TR of the header | `use_header_tr` | Scan & events: `_select` | No button: the TR of the header is taken when the scan is chosen. |
| "NIfTI file...": open a 4D NIfTI as the data | `load_nifti` | brkraw-viewer, Load menu | The window follows the image that the viewer shows (`_sync_nifti`). |
| Text: name of the opened file | `build_tab` | Scan & events, "Scan" list: `scans`, `_nifti_read` | |
| View: raw or preprocessed series in the viewer | `select_data`, `show_derived` | Step 2, "Show result" and "Close result": `show_result`, `close_result` | With a task the series shown is the one before filter and regression, which are applied in the GLM. |
| View: motion corrected series as an image of its own | `select_data` | Step 2, "Show motion corrected" and "Close motion corrected" (`show_motion`, `motion_corrected`, `close_motion`) | The window reapplies the motion parameters from step 2 before smoothing. |
| View: averaged series, the mean event as a 4D image | `select_data`, `_run_average` | Step 4, More options, "Average of" and "Show average image" (`show_average`, `average_images`) | Run the GLM first. Choose one condition while the viewer shows the scan. |
| View: SEM of the average as a 4D image | `select_data`, `_run_average` | Step 4, More options, "Average of" and "Show SEM image" (`show_average`, `average_images`) | Run the GLM first. The SEM needs at least two usable events for the selected condition. |
| Results of an earlier session offered again as "(cached)"; a cached brain mask taken instead of a new niseg run | `_cached_labels`, `_use_cached`, `run_niseg` | MISSING | Step 5 restores saved results and masks with "Open saved" (`open_output`), but cache reuse is never automatic. |
| Text in the status line: whether a result was written to the cache, read from it, or not written and why | `_cache_note`, `_done_status` | MISSING | The window reports saves and errors without a separate status message for each cache read or write. |
| Text in the status line: the results are discarded, or a running one is dropped, because another image was chosen | `job`, `reset_working` | MISSING | The window keeps results for each scan while the study is open. |
| Mask "auto (intensity)" | `analysis_mask` | Steps 3 and 4 without a brain mask: `signal_voxels` | Another rule: Otsu threshold of the signal. The command line still uses the intensity mask. |
| Mask from a label layer of the viewer | `set_mask`, `user_mask` | Step 1, Brain mask "layer: ...": `mask_options`, `make_mask` | The layer is read once; a later change of the layer does not change the mask. |
| Mask from a file | `load_mask` | Step 1, Brain mask "File...": `_on_mask`, `make_mask` | The file may have another grid than the scan. |
| Mask value: only one label of the mask layer | `user_mask` | Step 1, More options, "Mask label" (`mask_label_options`, `make_mask`) | Choose a label from a viewer layer. |
| Atlas (ROIs) from a label layer | `set_labels` | Step 1, Atlas: `atlas_options`, `choose_atlas` | |
| Atlas (ROIs) from a file | `load_labels` | Step 1, Atlas: `_on_atlas`, `choose_atlas` | A label table can be read with it; atlases of brkraw-tmpl are offered too. |
| Plot markers: events as bands, as lines, or off | `set_marker_mode`, `event_markers` | Step 4, "Events: average" and "run" (`set_event_marks`, `event_marks`) | Choose "Bands", "Lines" or "None" for each plot. The average shows a band only for events of equal, positive duration. |
| "Save all results..." | `save` | Step 5, "Save": `save_output` | Writes the locked steps with JSON records. Other file names. |
| Text in the status line: how many files were saved | `save` | Step 5, line below "Save": `output_line` | Names the folder and the steps, not the number of files. |
| Question before a file is overwritten | `save` | Step 5: `save_output` | No question: a scan that is saved already is refused, and another folder must be chosen. Command line: `--overwrite`. |
| Output folder of the Convert tab | `save` | Step 5, "Folder...": `set_output_folder` | Another default: the folder proposed for the study. |
| Setting `fmri.output_dir`: sub-folder of the results | `_subdir` | Command line: `output_folder` in `outputs.py` | The new window does not read it. |
| Options of the Convert tab: compressed files, JSON sidecars | `save` | Command line: `--no-compress`, `--sidecar` | Step 5 always writes `.nii.gz` and JSON. |
| Progress bar and status line | `prog`, `set_status` | Bottom of the window: `_build_bottom`, `_refresh_progress` | The bar shows the fraction in the runs of the steps, else it only moves. The text names the run, not the part of it that is computed. |
| "Run" at the bottom, for the sub-tab that is open | `action`, `on_tab_changed` | "Run" in steps 2, 3 and 4: `_on_run`, `_on_qc_run`, `_on_glm_run`, `_on_rest_run` | One button in each step. |
| "Cancel" | `cancel` | Bottom of the window: `_build_bottom` | Shown only while something runs. |
| "Log" | `open_log` | brkraw-viewer, its Log window | |
| Hint under the status line, and gray lines in place of a result: what a run needs first | `action`, `build_tab` | "Requires: ..." in each step: `requires` | |
| Tooltips, and gray lines that explain a control | `_tooltip`, `add_tip`, `build_tab` | Tooltips: `_Tooltip` | On other controls, with other texts. |
| **Preprocess** | | | |
| Discard first N volumes (off, 4) | `preprocess_steps` | Scan & events, "Leave out": `set_left_out` | Default 0. It holds for all steps, not only for the preprocessed series. |
| Motion correction (off) | `_run_preprocess` | Step 2, "Motion correction": `_preprocess_body` | Now on by default. |
| Motion reference: mean or first (mean) | `preprocess_steps` | Step 2, More options, "Motion reference": `_on_reference` | A volume number can be typed too. |
| Detrend with a polynomial order (on, 1) | `preprocess_steps` | Command line: `rest --detrend` | No control in step 2: a linear drift is taken out when there is no high-pass, else the filter does it. |
| Temporal filter: none, high-pass, band-pass (none) | `preprocess_steps` | Step 2, "Filter": `_preprocess_body` | Low-pass is new. Default: high-pass with a task, band-pass at rest. The GLM refuses low-pass and band-pass. |
| High-pass cutoff (128) | `preprocess_steps` | Step 2, "Keep above": `_preprocess_body` | Default from the events: 128 s or twice the longest cycle, whichever is longer. |
| Unit of the cutoff: s or Hz, with the value in the other unit | `cutoff_other_unit` | Step 2, text under the field: `_refresh_preprocess` | Typed in Hz only; the seconds are shown. |
| Band-pass low and high (0.01, 0.1 Hz) | `preprocess_steps` | Step 2, "Keep ... to ... Hz": `_preprocess_body` | The high limit is lowered when the TR does not allow 0.1 Hz. |
| Warning that the high-pass removes the task | `highpass_warning`, `task_cycles` | Step 2, warnings: `estimate` | Another limit: it warns when the task cycle itself is filtered out; the old one when the cutoff was below twice the cycle. |
| Regression of motion: 6, 12 or 24 columns (off, 6) | `preprocess_steps` | Step 2, "Motion" under "Take out": `_preprocess_body` | With a task it is fitted in the GLM, not before it. |
| Regression of the global signal (off) | `preprocess_steps` | Step 2, "Global signal": `_preprocess_body` | Needs the brain mask of step 1. |
| Spatial smoothing, FWHM in mm (off, 0.5) | `preprocess_steps` | Step 2, "Smooth": `_preprocess_body` | Now on by default. It runs before the filter and the regression, not after them. |
| Normalize: none, grand mean, percent, z-score | `preprocess_steps` | Step 2, More options, "Normalize" (`set_field`, `normalize`) | Choose "None", "Grand mean", "Percent change" or "z-score". At rest, normalization runs last. For a task, the viewer shows the normalized series and the GLM uses the unscaled series. |
| Run preprocessing; at least one step is required | `run_preprocess` | Step 2, "Run" (`run_preprocess`) | Slice timing comes before motion correction and smoothing. At rest, filtering and regression share one fit before normalization. |
| Text in the status line: the steps that were done | `_run_preprocess` | Step 2, its fields, which are locked after the run: `_refresh_preprocess` | No sentence that lists them. |
| Files of the preprocessed series in the cache folder | `_cache_write` | Step 2: `run_preprocess` | The same writer; a folder for each run, which a later session does not look for. |
| Files of the motion corrected series in the cache folder | `_run_preprocess`, `_cache_write` | MISSING | Step 2 rebuilds the image from motion parameters (`show_motion`) and keeps a separate unsmoothed series only for resting scans with smoothing (`write_more`). |
| **Brain mask** | | | |
| niseg model | `niseg_settings`, `run_niseg` | Step 1, Brain mask "niseg: ...": `load_sources`, `mask_options` | |
| Setting `fmri.niseg.model`: the model chosen at the start | `niseg_settings` | Step 1, "Brain mask" and "Make" (`load_sources`, `mask_preset`) | If the configured model is installed, click "Make" to use it for the first mask. |
| niseg device: cpu or gpu | `niseg_settings`, `run_niseg` | Step 1, More options, "niseg runs on" (`set_niseg_device`) | The study starts with `fmri.niseg.device`. The window explains when the GPU is unavailable. |
| Input: temporal mean or the underlay (temporal mean) | `run_niseg`, `underlay_image` | Step 1, "Anatomy": `anatomy_options`, `set_anatomy` | Another default: the underlay. A 3D scan of the study can be chosen too. |
| Run: make the brain mask | `run_niseg` | Step 1: `make_mask` | Starts with the choice in the list. The mask is made on the grid of the anatomy. |
| Label layer "brain (niseg)", editable, taken as the Mask | `run_niseg` | Step 1, layer "Brain mask" with "Edit": `edit_mask`, `use_mask` | An edit counts only after "Use". |
| Text: the underlay has another grid than the scan, with matrix and voxel size of both | `refresh_niseg_match` | Step 1, "Underlay on another grid" below "Atlas" (`underlay_line`, `grid_text`) | The message appears when the grids differ. |
| Text: check of the mask | `refresh_niseg_result` | Step 1, line under the mask: `mask_line`, `_volume_doubt` | Volume in mm3 and a doubt about the size. |
| Files of the brain mask in the cache folder | `run_niseg`, `_niseg_paths` | Step 5, "Save": `_mask_files` | Written only with "Save", as NIfTI; until then the mask is in memory. |
| Text: niseg or its models are not installed | `refresh_niseg` | Step 1, line under the mask: `load_sources` | |
| **Paradigm** | | | |
| Table of events (onset, duration, condition) | `build_tab` | Scan & events, "Edit...": `_EventsEditor` | A window of its own; changes count after "OK". |
| "Load events.tsv" | `load_events` | Events, "Open...": `open_file` | |
| "Save events.tsv" | `save_events` | Events, "Save...": `save_file` | The old one wrote three columns; the new one keeps other columns too. |
| "Remove selected", several rows at once | `remove_events` | Events, "Delete": `delete` | One row at a time. |
| "Add" an event (0, 10, stim) | `add_event` | Events, "Add": `add` | A row can be changed too (`change`). |
| Rename a condition in all events | `rename_condition` | Scan & events, "Edit...", then "Rename all" (`rename`, `renamed_events`) | Select an event and type the new condition name before you click "Rename all". Confirm any merge and click "OK". |
| "Generate blocks" (first onset 10, on 20, off 20, 5 repeats, stim) | `generate_blocks` | Events, "Blocks...": `open_blocks`, `add_blocks` | First onset 20 s, not 10 s. The blocks are added; the old ones replaced all events. |
| Text: from when the onsets count, and by how much they were shifted | `refresh_data` | Events, text of the window: `_EventsEditor` | Onsets count from the first stored volume, also when volumes are not used. |
| Events outside the run are refused | `check_events_in_run` | Events, "OK": `set_events` | Refused when the events are entered; the old tab refused at the GLM run. |
| **Average** | | | |
| Data for the average: raw, motion corrected or preprocessed | `set_input`, `input_options` | Step 4, curves: `place_curves` | Always the result of step 2. The command `average` takes the raw scan. |
| Seconds before the event (2) | `run_average` | Command line: `average --pre` | Its default is two TR and at least 2 s. In step 4 it is fixed at 5 s. |
| Seconds after the event (20) | `run_average` | Command line: `average --post` | In step 4 it is fixed: the longest event and 20 s. |
| Condition: all or one (all) | `run_average` | Step 4, More options, "Average of" (`average_options`, `place_curves`) | Choose one condition for the image. The plot shows a separate curve for each condition. |
| "% change from pre" (on) | `run_average` | Step 4, curves: `place_curves` | Always percent. The command line writes signal units. |
| Run the average | `run_average` | Step 4, curves (`make_glm_curves`) or More options, "Show average image" (`show_average`) | The curve covers one place. The image covers every voxel in the GLM mask. The `average` command uses a mask or labels. |
| Text in the status line: how many events were averaged | `_run_average` | Step 5, PDF of the GLM, beside the curves of a place: `_glm_curves` in `quality_pdf.py` | One number for each condition; not in the window. Command line: `average --labels` writes it as `n_events`; without labels it is not given. |
| Text in the status line: how many events were skipped | `_run_average` | Command line: warnings of `average` | One line for each event that is not used, with the reason; no total. Step 3 shows "N of M events in the run", which is another rule: an event whose window leaves the run still counts there. |
| Files of the averaged series in the cache folder | `_run_average`, `_cache_write` | Step 5, More options, "Event average as 4D images", then "Save" (`_add_average`) | Step 5 writes one 4D NIfTI file per condition with a complete event window. These files go in the output folder only. |
| File of the SEM of the averaged series in the cache folder | `_run_average`, `_sem_path` | Step 5, More options, "Event average as 4D images", then "Save" (`_add_average`) | Step 5 writes a separate SEM image for each condition with at least two usable events. These files go in the output folder only. |
| **GLM, model** | | | |
| Data for the GLM: raw, motion corrected or preprocessed | `set_input`, `input_options` | Step 4: `run_glm` | Always the result of step 2, which must have run. Raw data: command line `glm`. |
| GLM on the averaged block | `glm_block_events`, `_run_glm` | Step 4, More options, "GLM on the averaged block" (`set_glm_field`, `run_glm`) | The GLM fits one averaged block per condition. Its p values apply only to the averaged data. |
| HRF model: double-gamma or block | `hrf_option` | Step 4, "Response": `glm_options` | More choices: rodent responses, gamma, gaussian, FIR, boxcar, own curves. |
| HRF peak, undershoot and ratio (6, 16, 0.1667) | `hrf_params` | Step 4, "Save as...": `_ResponseEditor`, `save_response` | Changed values are saved as a response with a name. |
| "Reset to SPM canonical" | `reset_hrf` | Step 4, "Response", human (SPM): `glm_options` | No button; choose the response again. |
| HRF derivatives: none, time, time and dispersion (none) | `describe_glm_model`, `run_glm` | Command line: `glm --derivative` | |
| Drift cutoff of the GLM (128 s), with the value in Hz | `run_glm`, `cutoff_other_unit` | Step 2, "Keep above": `_preprocess_body` | One filter for both. Command line: `glm --drift-cutoff`, in Hz. |
| Warning on the drift cutoff, and text "data already high-passed" | `refresh_hp`, `applied_highpass` | Step 2, warnings: `estimate` | The second text has no counterpart: the data are filtered only once. |
| AR(1) (off) | `run_glm` | Command line: `glm --ar1` | Never used in step 4. |
| Contrasts typed as weights, one per line | `_contrast_vectors`, `contrasts_text` | Command line: `glm --contrast` | Another form: the tab takes `name: w1 w2`, one weight for each condition; the command line takes `NAME=EXPR`, where EXPR is an expression such as `a-b`, or weights with commas over the columns of the design. Step 4, "Compare", is a fixed list. |
| Contrasts filled in from the conditions | `default_contrasts` | Step 4, "Compare": `comparisons` | Each condition against rest; each pair of conditions is new. |
| Text of the model: regressors, HRF, drift | `describe_glm_model` | Command line: `glm --sidecar` | Step 4 describes the response. Step 5 saves the settings in JSON. |
| Picture of the HRF | `draw_hrf`, `hrf_curve` | Step 4, graph under "Response" (`response_curve`, `_refresh_picture`) | The graph needs a known TR. FIR and boxcar have no curve. |
| "Run GLM" | `run_glm` | Step 4, "Run": `run_glm` | |
| **GLM, results** | | | |
| Contrast of the maps | `current_contrast` | Step 4, "Compare": `_on_glm_choice` | |
| Threshold abs(z) (3.1) and "Apply" | `update_layers` | Step 4, "Threshold p <" (`set_glm_field`) | The default is a two-sided p of 0.001. |
| Two-sided, on or off (on) | `make_clusters`, `update_layers` | Step 4, More options, "Two-sided" (`set_glm_field`) | Turn it off to test only values above zero. |
| Maps table: show or hide a map | `update_layers` | Step 4, "Map", "Remove" and "Show map" (`set_glm_view`) | "Maps on the scan" lists the maps on display. |
| Maps of t and p | `map_keys`, `update_layers` | Step 5, files: `_glm_files` | Files only, no layers. Command line: `glm`. |
| Map of z | `map_keys`, `update_layers` | Step 4, "Map": `glm_map` | Only voxels of the clusters are drawn. |
| Map of beta | `map_keys`, `update_layers` | Step 4, "Map", % change: `glm_map` | In percent of the mean, not in signal units. Command line: `glm` writes beta. |
| Map of the standard error | `map_keys`, `update_layers` | Command line: `glm` | A file, no layer. |
| Map of -log10 p | `map_keys`, `update_layers` | Step 4, "Map", "-log10 p" (`glm_map`, `shown_map`) | Only voxels in the displayed clusters appear. |
| Map of R2 | `map_keys`, `update_layers` | Step 4, "Map", "R2" (`glm_map`, `shown_map`) | This map covers all voxels in the model. |
| Map of the residual SD | `map_keys`, `update_layers` | Step 4, "Map", "residual SD" (`glm_map`, `shown_map`) | This map covers all voxels in the model. |
| Text in the status line: how many maps were computed, and how many are shown | `_run_glm`, `_run_rest`, `apply_layers` | MISSING | Step 4 lists the GLM maps under "Maps on the scan" without giving either count. |
| Several maps shown at the same time | `update_layers` | Step 4, "Maps on the scan", "Keep map" (`_on_glm_keep`, `set_glm_view`) | Keep the current GLM map, then choose another map or comparison. |
| Color map of a map | `set_map_style` | brkraw-viewer, Layers box | Another default: one color map above 0 and another below. |
| Min and Max of a map | `set_map_style`, `check_range` | brkraw-viewer, Layers box, "Min" and "Max" | |
| Auto range of a map | `auto_window` | brkraw-viewer, Layers box, "Auto" | |
| "Sym": range symmetric around 0 | `symmetric_range` | brkraw-viewer, Layers box, "Negative" | No button of that name; a signed map is drawn from the start with the same range on both sides. |
| Layers "GLM ..." in the viewer (alpha 0.7) | `update_layers` | Step 4, "Maps on the scan" (`_glm_layer`, `_put_layer`) | Each map has its own layer with alpha 1. |
| Min voxels of a cluster: a number | `make_clusters` | Step 4, "Smallest cluster": `set_glm_view` | With a correction the number can only raise the limit. |
| Min voxels "auto": family-wise error 0.05 | `make_clusters` | Step 4, "Correction": `glm_options` | |
| "advanced": show or hide the next two settings (off) | `toggle_adv` in `build_tab` | Step 4, "More options" (`_on_glm_more`, `_cluster_rows`) | |
| Connectivity: 6, 18 or 26 | `make_clusters` | Step 4, More options, "Connectivity" (`glm_options`, `set_glm_field`) | The default is 26 neighbors. |
| Number of simulations (1000) | `make_clusters` | Step 4, More options, "Simulations" (`set_glm_field`) | Cluster correction uses 1000 simulations by default. |
| "Find clusters" | `find_clusters_gui`, `make_clusters` | Step 4, "Clusters", "Connected voxels" or "By atlas region", then "Run" (`_clusters_by_rows`, `run_glm`, `region_clusters`) | For regions, choose an atlas in step 1. Click "All regions" to select a subset. Each region can have one cluster per sign. "Drop parts below the estimated size" tests each connected part separately. |
| Clusters as an editable label layer with names and colors | `make_clusters` | Step 4, "Make label layer" (`make_cluster_layer`) | The viewer gets an editable copy of the displayed clusters. |
| Table of clusters: number, sign, voxels, mm3, peak, position | `show_cluster_popup` | Step 4, table: `glm_table` | In the panel, not a window of its own. The position is a voxel, not mm; the sign is that of the peak; the number of a cluster is only in the PDF of step 5. |
| "Show clusters": open the window of the table again | `show_cluster_popup` | Step 4, table: `_refresh_four` | No button: the table stays in the panel while there are clusters. |
| Title of that window: contrast, threshold, smallest size | `cluster_title` | Step 4, "Compare", "Threshold p <" and the text below: `glm_lines` | The threshold is a p, not z. |
| Text in the status line: how many clusters were found | `make_clusters` | Step 4, table: `glm_table` | One row for each cluster; the number is not written. |
| Column p (FWE) of each cluster | `make_clusters` | Step 4, "p (FWE)" in the cluster table (`cluster_rows`, `cluster_texts`) | The column is blank without simulations. For "By atlas region", it shows the p value of the largest connected part. |
| Sort the table by a column | `sort_by` | Step 4, click a column heading in "Clusters" (`_on_glm_sort`, `sorted_clusters`) | Click again to reverse the order. |
| Text: the smallest size that "auto" found | `make_clusters` | Step 4, text: `glm_lines` | |
| Text: no cluster, and the largest value in the mask | `make_clusters` | Step 4, text: `glm_lines` | Says that no voxel passes, without the largest value. |
| Click on a cluster: crosshair to its peak | `on_cluster_row`, `select_cluster` | Step 4, table: `show_cluster` | |
| "go to" the centroid instead of the peak | `select_cluster` | Step 4, "Go to", "Centroid" (`_on_glm_goto`, `show_cluster`) | Click a cluster row. The window warns if its centroid falls outside the cluster. |
| Double click on a cluster: its time plot | `build_tab`, `plot_time` | Step 4, "Curves of" Cluster: `curve_options` | One click; the curves follow the crosshair. |
| Time plot at the crosshair | `show_time_plot`, `glm_series` | Step 4, "Curves of" Voxel: `curve_options` | Drawn again when the crosshair moves. |
| Time plot of a cluster, chosen in a list | `cluster_choices`, `show_time_plot` | Step 4, "Curves of" Cluster: `curve_options` | The cluster at the crosshair. |
| Time plot of a ROI, chosen in a list | `roi_choices`, `show_time_plot` | Step 4, "Curves of" ROI: `_roi` | The ROI selected in the viewer, else the last one drawn. |
| Time plot of a label, chosen in a list | `label_choices`, `show_time_plot` | Step 4, "Curves of" Atlas region: `atlas_regions` | Regions of the atlas of step 1 only. |
| Fitted curve beside the data | `glm_series` | Step 4, curves: `draw_curves` | |
| SEM band of an averaged curve | `averaged_region` | Step 4, curves: `draw_curves` | |
| "each condition's fit" | `glm_series` | Step 4, curves: `draw_curves` | No switch: the fit is colored by condition. |
| Plot window of the viewer with CSV export | `_plot_show` | Step 4, "Keep", and step 5: `keep_curves`, `_glm_files` | Drawn in the results panel; kept curves are saved as TSV. |
| **Resting state** | | | |
| Data for resting state: motion corrected or preprocessed | `set_input`, `input_options` | Step 4: `run_rest` | Always the result of step 2. The command `rest` takes the raw scan with its own options. |
| "restrict to mask", on or off (on) | `run_rest` | Step 4, More options, "Restrict to mask" (`set_rest_field`) | Turn it off to use voxels with signal. |
| Text beside it: the mask that is used | `sync_restrict_text` | Step 4, first line (`_rest_head`, `_four_head`) | The line identifies the brain mask or the voxels with signal and gives the voxel count. |
| ALFF (on) | `run_rest` | Step 4, "Compute": `_rest_body` | |
| fALFF (on) | `run_rest` | Step 4, "Compute": `_rest_body` | |
| Band of ALFF and fALFF (0.01, 0.1 Hz) | `run_rest` | Command line: `rest --band` | Step 4 takes the band of the band-pass of step 2. |
| ReHo (off) | `run_rest` | Step 4, "Compute": `_rest_body` | Now on by default. |
| ReHo neighbors: 7, 19 or 27 (27) | `run_rest` | Step 4, More options, "ReHo neighbors" (`rest_options`, `set_rest_field`) | The count includes the voxel itself. |
| FC strength (off) | `run_rest` | Command line: `rest --metrics` | |
| Seed FC from the voxel at the crosshair | `run_rest` | Step 4, "Seed", at the crosshair: `rest_options` | A ball with a radius, not one voxel; Fisher z, not r; follows the crosshair. Command line: `rest --seed`. |
| Seed FC from a label of a label layer | `label_choices`, `run_rest` | Step 4, "Seed", a region: `rest_options` | Regions of the atlas of step 1. |
| FC matrix of the labels of a layer (off) | `compute_fc_matrix` | Step 4, results panel: `rest_matrix`, `_draw_matrix` | Regions of the atlas of step 1. Made with every run, with and without the global signal. |
| Fisher z of the matrix (off) | `_fc_build` | Command line: `rest --labels` | Step 4 shows r; the command line always writes Fisher z. |
| Text: number of labels found | `refresh_fc_summary` | Step 4, line of the matrix: `matrix_line` | |
| "Calculate" | `run_rest` | Step 4, "Run": `run_rest` | |
| "Plot FC matrix": window with the matrix | `open_fc_window` | Step 4, results panel: `_draw_matrix` | |
| Value of a cell under the pointer | `open_fc_window` | Step 4, results panel: `pick_pair` | By a click, not by pointing. |
| "Save": the matrix as PNG | `write_fc_png` | Step 5, More options, "Matrix as PNG", then "Save" (`_add_extras`, `matrix_png`) | With atlas regions, the output includes matrices with and without global signal regression. |
| "Save CSV": the matrix | `save_fc_csv` | Step 5: `_rest_files` | A TSV file. |
| File `fc_timeseries.csv`: the series of the labels | `fc_series_rows` | Step 5, More options, "Label time series as CSV", then "Save" (`_add_extras`, `_write_csv`) | Each file in `figures/` with the suffix `_timeseries.csv` gives time in seconds and one column per atlas region. |
| File `fc_matrix.json`: labels, band, mask | `fc_sidecar` | Step 5, JSON records: `_rest_files` | |
| Table of the maps: show or hide | `rest_set`, `rest_select` | Step 4, "Map": `set_rest_view` | One map at a time. |
| Click on the name of a map: only this map, on top and selected | `rest_select` | Step 4, "Map": `set_rest_view` | The layer is not selected in the Layers box. |
| Color map, Min, Max, Auto, "Sym" of the maps | `rest_set`, `_rest_window` | brkraw-viewer, Layers box | As for the GLM maps. |
| Layers "RS ..." in the viewer | `_rest_add` | Step 4, one layer: `_rest_overlay` | |
| "Save maps": only the results of the resting state | `save` | Step 5, "Save": `save_output` | Saves all locked steps together. |
| **QC** | | | |
| Data for QC: raw, motion corrected or preprocessed | `set_input`, `input_options` | Step 3, "Check": `set_qc_stage` | Original scan or preprocessed; not the motion corrected series alone. |
| FD radius (5 mm) | `run_qc` | Step 2, More options, "Head radius": `_preprocess_body` | Command line: `qc --radius`. |
| Motion correction for QC alone (off) | `_run_qc` | Command line: `qc --motion-correct` | Step 3 takes the motion that step 2 found. |
| "Load motion": parameters from a file | `load_motion` | Step 2, More options, "Motion file": `read_motion_file` | Stricter: exactly six columns, rotations in radians. |
| Motion file `.par` with the rotations first | `load_motion` | Step 2, More options, "Motion file", "Choose..." (`read_motion_file`, `in_order`) | A `.par` file lists rotations in radians first, then translations in mm. The command line reads the same order. |
| "Run QC" | `run_qc` | Step 3, "Run": `run_qc` | |
| Picture of the translations | `draw_motion`, `motion_series` | Step 3, "Check", "preprocessed", then "Run" (`_draw_qc`) | With motion parameters from step 2, "Translation" shows three curves in mm. |
| Picture of the rotations | `draw_motion`, `motion_series` | Step 3, "Check", "preprocessed", then "Run" (`_draw_qc`) | With motion parameters from step 2, "Rotation" shows three curves in degrees. |
| Picture of FD, with the spikes marked | `draw_motion`, `draw_qc_plots` | Step 3, curve of the motion: `_draw_qc` | Another measure: the mean displacement of the voxels, not the sum of the parameters. |
| "Plot in viewer": the motion in the plot window of the viewer | `show_motion_plot` | Step 3, "Plot in viewer" (`plot_motion`) | The button appears when the report has motion parameters. The viewer plots all six against volume number. |
| Picture of DVARS, with the spikes marked | `draw_qc_plots` | Step 3, curve "DVARS over its median": `_draw_qc` | Another scale. |
| Limits of a spike: FD 0.5 mm, DVARS 1.5 (fixed) | `compute_qc` | Step 2, More options: `_preprocess_body` | Can be changed. Defaults 0.05 mm and z 2.5. Command line: `qc --fd-thr`, `qc --dvars-thr`. |
| Line of tSNR: mean, median, percentiles | `qc_tsnr_line` | Step 3, table: `qc_rows` | The median only. |
| Histogram of tSNR | `draw_tsnr`, `_hist_plot` | Step 5, PDF: `_distribution` in `quality_pdf.py` | Not in the window. |
| Layer of tSNR | `qc_select`, `_qc_add` | Step 3, layer: `_follow_qc` | Range from the 2nd to the 98th percentile; it was the 1st to the 99th. |
| Layer of the mean image | `qc_select`, `_qc_add` | Command line: `qc` | A file, no layer. A page of the PDF of step 5 shows it too. |
| Layer of the SD | `qc_select`, `_qc_add` | Command line: `qc` | A file, no layer. |
| Table of the QC maps: show or hide; a click on a name shows only this map | `qc_set`, `qc_select` | brkraw-viewer, Layers box | Step 3 draws one map, tSNR, so there is nothing to choose. |
| Color map, Min, Max, Auto, "Sym" of the QC maps | `qc_set`, `_qc_window` | brkraw-viewer, Layers box | As for the GLM maps. |
| Text: list of the spikes | `draw_qc` | Step 3, marks in the curves: `_draw_qc` | As a column in the TSV of step 5. |
| Text in the status line: how many spikes were found | `_run_qc` | Step 3, table: `qc_rows` | One number for the motion and one for DVARS, not both together. |
| Text: smallest and largest estimated motion | `draw_qc` | Step 3, "Translation" and "Rotation" below the table (`qc_lines`, `motion_ranges`) | The preprocessed report gives the range of each available motion parameter. |
| Text: summary numbers | `draw_qc`, `compute_qc` | Step 3, table: `qc_rows` | Other items; the old numbers are in `qc.json` of the command line. |
| "Carpet" | `show_carpet` | Step 5, PDF: `_carpet` in `quality_pdf.py` | Not in the window. |
| "Save report..." as PDF | `save_qc_report` | Step 5, PDF: `write` in `quality_pdf.py` | Other pages; written with "Save". |
| "Save report..." as PNG | `save_qc_report` | Step 5, More options, "Report pages as PNG", then "Save" (`_quality_files`, `_add_pages`) | Each PDF page also gets a PNG file. |
| **Files of "Save all results..."** | | | |
| Maps of the GLM as NIfTI | `save` | Step 5, "Save" (`_glm_files`) | The files include effect, t, z, p, -log10 p, R2 and residual SD. The command line also writes beta and its standard error. |
| Maps of the resting state as NIfTI | `save` | Step 5: `_rest_files` | FC strength: command line. |
| Maps of QC as NIfTI: tSNR, mean, SD | `save` | Command line: `qc` | Step 5 writes tSNR only, of the detrended series. |
| File `qc.json` | `save` | Command line: `qc` | Step 5 writes a JSON report with other items. |
| File `motion.tsv`: six parameters, FD, DVARS | `save` | Command line: `qc --motion-correct` | Step 5 writes a TSV with displacement, DVARS and marks, without the six parameters. |

Some methods of `FmriController` have no control in the tab and are not in the table: `compute_average`
(and with it the file `average.tsv` of `save`), `compute_window`, `show_window` and `rest_view`.

## What other modules import from viewer.py

- `window_model.py` (`run_preprocess`, `show_result`), `window_model_analysis.py`
  (`read_preprocessed`) and `window_model_output.py` (`_series_files`, `_read_preprocessed`):
  `FmriController`, of which they use only the static methods `_cache_paths`, `_cache_write` and
  `_cache_read`. These need `int16_encode`, `int16_decode`, `_jsonable` and `CACHE_VERSION` of
  `viewer.py`.
- `scripts/docs_screenshots.py`: `hook`.
- Tests of the new window (`test_window_steps.py`, `test_scan_like_window.py`): the same cache
  methods of `FmriController`.
- Tests of the earlier tab itself: `test_core_v03.py`, `test_fmri_cache.py`, `test_fmri_curves.py`,
  `test_fmri_data_per_action.py`, `test_fmri_tab_layout.py`, `test_fmri_tab_v04.py`,
  `test_glm_results_layout.py`, `test_mask_layers.py`, `test_niseg.py`, `test_qc_tsnr.py`,
  `test_rest_layout.py` and `test_viewer_hook.py`; through `test_fmri_tab_layout.py` also
  `test_fmri_tab_grid.py` and `test_fmri_scroll_align.py`.
