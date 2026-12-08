import os
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.patches import Ellipse, Rectangle
from tqdm import tqdm

import PyQt5
import pyqtgraph as pg
from astropy.io import fits
from astropy.table import Table
import pandas as pd

###############################################################################
from .utils.utils_astro.cat_manip import match_cat2
from .utils.utils_plots.plot_utils_general import *
from .utils.utils_Qt.selectable_classes import SelectableEllipse, SelectableScatter, SelectSources, ellipse_maker_ROI
from .utils.utils_Qt.utils_general import make_handles, InRectangle, make_full_color
from .utils.utils_general.utils_general import make_colnames_mapping_dict, has_world_coordinates
from .utils.utils_general.read_any_cat import read_any_cat
from .utils.utils_LaTeX.catalog_to_latex import catalog_to_latex

##############################################################################
# Default color format is color = [R, G, B, contour opacity, fill opacity] #
##############################################################################



def open_cat(cat_path) :
    header = None
    if '.fits' in cat_path :
        cat = Table.read(cat_path, format='fits')
        with fits.open(cat_path) as hdul :
            if len(hdul) > 1 :
                header = [ hdul[i].header for i in range(len(hdul)) ]
            else :
                header = hdul[0].header
    else :
        with open(cat_path, 'r') as raw_cat :
            first_line, second_line = raw_cat.readlines()[0:2]
            start_line = 1 if second_line.startswith('--') else 0
        if len(first_line.split()) > len(first_line.split(',')) :
            cat_df = pd.read_csv(cat_path, sep=r"\s+", skip_blank_lines=True, comment='#')[start_line:].apply(pd.to_numeric, errors='coerce')
        else :
            cat_df = pd.read_csv(cat_path, skip_blank_lines=True, comment='#')[start_line:].apply(pd.to_numeric, errors='coerce')
        cat = Table.from_pandas(cat_df)
        # Check that we have a catalog with world coordinates
        if not has_world_coordinates(cat) :
            cat = read_any_cat(cat_path)
            if not has_world_coordinates(cat) :
                raise ValueError("Catalog does not have world coordinates")
    return cat, header

def initialize_catalog(cat) :
    path = None
    header = None
    if isinstance(cat, str) :
        path = cat
        cat, header = open_cat(cat)
    elif isinstance(cat, list) :
        raise NotImplementedError("Merging catalogs from a list of catalog paths is not implemented yet.")
    elif not isinstance(cat, Table) :
        raise TypeError(
            'cat must be a file path (str), a list of paths, or an astropy.table.Table; '
            f'got {type(cat).__name__}'
        )
    return cat, header, path

def make_uniform_names_cat(cat, use_default_names=True) : #TO DO: add semimajor_axis and semiminor_axis as standard names for ellipticity parameters
    uniform_names_cat = cat.copy()
    colnames_mapping_dict = make_colnames_mapping_dict(cat, use_default_names=use_default_names)
    if colnames_mapping_dict['ra'] is None :
        raise ValueError("Coordinate columns not found in catalog. Standard names are \
            ('ra', 'dec') or ('ALPHA_J2000', 'DELTA_J2000') or ('X_WORLD', 'Y_WORLD') \
            or any lower-uppercase variation of these names. If you want to use custom names, \
            use Catalog(cat, use_default_names=False) to manually select the columns.")

    print('Using the following columns as coordinates and ellipticity parameters:\n', colnames_mapping_dict)
    
    ### Adding the standard columns to the catalog from the colnames_mapping_dict ###
    for colname, mapped_colname in colnames_mapping_dict.items() :
        if mapped_colname is not None :
            if colname in uniform_names_cat.colnames :
                uniform_names_cat[colname] = uniform_names_cat[mapped_colname]
            #elif colname in ['ra', 'dec'] :
            #    uniform_names_cat.rename_column(mapped_colname, colname)
            else :
                uniform_names_cat.add_column( uniform_names_cat[mapped_colname], name=colname )

    return uniform_names_cat, colnames_mapping_dict



class Catalog :
    def __init__(self, cat, Image=None, workspace=None, color=[0., 1., 1., 0., 0.5], use_default_names=True, ellipticity_units=None, verbose=True) :
        self.Image = Image
        self.workspace = workspace
        
        self.xy_axes = None
        self.use_default_names = use_default_names
        self.ellipticity_units = ellipticity_units
        self.verbose = verbose
        
        cat, self.header, self.path = initialize_catalog(cat)

        ##### Standardize the column names #####
        self.cat, self._colnames_mapping_dict = make_uniform_names_cat(cat)

        ##### If no Image instance is provided, create one with the mean coordinates of the catalog #####
        if self.Image is None :
            from .image import Image   # local import to avoid a circular import with image.py
            ra_mean = float(np.mean(self.cat['ra']))
            dec_mean = float(np.mean(self.cat['dec']))
            self.Image = Image(wcs=(ra_mean, dec_mean), workspace=self.workspace)
        if self.Image.ImageView is None :
            self.Image.plot_image()
        
        ##### Add filler ellipticity columns if not found in the catalog #####
        if self._colnames_mapping_dict['a'] is None :
            size = np.min([self.Image.image_data.shape[0], self.Image.image_data.shape[1]]) / 1000
            self.cat['a'] = np.full(len(self.cat), size)
            self.cat['b'] = np.full(len(self.cat), size)
            self.cat['theta'] = np.full(len(self.cat), 0.)

        ##### Add the image coordinates #####
        x, y = self.Image.world_to_image(self.cat['ra'], self.cat['dec'], unit='deg')
        self.cat['x'] = x
        self.cat['y'] = y

        ##### Adjust the ellipticity parameters to the image units #####
        self.adjust_ellipticity_parameters_to_image_units()


        self.qtItems = [] #np.empty(len(self.cat), dtype=PyQt5.QtWidgets.QGraphicsEllipseItem)
        #self.qtItems = [PyQt5.QtWidgets.QGraphicsEllipseItem() for _ in range(len(self.cat))]
        self.qtItems_column = [] #np.empty(len(self.cat), dtype=pg.TextItem)
        #self.qtItems = np.empty(len(self.cat), dtype=utils.utils_classes.selectable_ellipse.SelectableEllipse)
        self.color = color if color is not None else [0., 1., 1., 0.5, 0.]
        self.selection_mask = np.full(len(self.cat), False)
        self.x_axis_cleaned = np.full(len(self.cat), None)
        self.y_axis_cleaned = np.full(len(self.cat), None)
        self.Scatter_widget = None
        
        #self.is_plotted = False
        #self.is_plotted_column = False
    
    
    def _vprint(self, *args, **kwargs) :
        if self.verbose :
            print(*args, **kwargs)
    
    def adjust_ellipticity_parameters_to_image_units(self, ellipticity_units=None) :
        if ellipticity_units is not None :
            self.ellipticity_units = ellipticity_units
        
        if self._colnames_mapping_dict['a'] == 'A_IMAGE' and self._colnames_mapping_dict['b'] == 'B_IMAGE' and ellipticity_units is None :
            self._vprint("Ellipticity parameters are 'A_IMAGE' and 'B_IMAGE' from the catalog. \
                          Make sure you are currently using an image with the same WCS as the one used to create the catalog.")
        else :
            if self.ellipticity_units is None :
                self.ellipticity_units = input(f"Ellipticity columns are: {self._colnames_mapping_dict['a']} and {self._colnames_mapping_dict['b']}. \
                                                 What are the units? [PIXEL][arcsec][deg]").strip().lower()
                if self.ellipticity_units not in ['arcsec', 'deg'] :
                    self._vprint("Using default units 'pixel'.")
            if self.ellipticity_units == 'deg' :
                self.cat.replace_column( 'a', self.cat['a']/(self.Image.pix_deg_scale) )
                self.cat.replace_column( 'b', self.cat['b']/(self.Image.pix_deg_scale) )
            elif self.ellipticity_units == 'arcsec' :
                self.cat.replace_column( 'a', self.cat['a']/(self.Image.pix_deg_scale*3600) )
                self.cat.replace_column( 'b', self.cat['b']/(self.Image.pix_deg_scale*3600) )

    def make_mask_naninf(self, xy_axes) :
        x_axis = self.cat[xy_axes[0]]
        y_axis = self.cat[xy_axes[1]]
        
        nan_mask = np.logical_not(np.isnan(x_axis)) & np.logical_not(np.isnan(y_axis))
        inf_mask = (x_axis!=np.inf) & (y_axis!=np.inf)
        #extremes_mask = (x_axis>0) & (x_axis<50)
        self.mask_naninf = nan_mask & inf_mask
        self.x_axis_cleaned = x_axis[self.mask_naninf]
        self.y_axis_cleaned = y_axis[self.mask_naninf]
        
        self.cat = self.cat[self.mask_naninf]
        self.plot()
        #self.qtItems = np.empty(len(self.cat), dtype=PyQt5.QtWidgets.QGraphicsEllipseItem)
        self.selection_mask = np.full(len(self.cat), False)
    
    def plot(self, scale=1., color=None, text_column=None, linewidth=3, marker=None) :
        self.clear()
        self._vprint('Plotting...')
        x = self.cat['x']
        y = self.cat['y']
        semi_major = self.cat['a'] * scale
        semi_minor = self.cat['b'] * scale
        angle = self.cat['theta']
        for i in tqdm(range(len(semi_major))) :
            ellipse = self.plot_one_object(x[i], y[i], semi_major[i], semi_minor[i], angle[i], i, \
                                           color=color, linewidth=linewidth, marker=marker, size=scale*15.)
            self.qtItems.append(ellipse)
        
        if text_column is not None:
            self.plot_column(text_column, color=color)
    
    def plot_column(self, text_column, color=None, n_digit=3):
        self.clear_column()
        self._vprint('Plotting...')
        if text_column not in self.cat.colnames:
            self._vprint(f"Column '{text_column}' not found in catalog")
            return
        
        color = self.color if color is None else color
        color = list(np.array(self.color[:3])*255)
        
        for i in tqdm(range(len(self.cat))) :
            to_plot = self.cat[text_column][i]
            text = to_plot if type(to_plot) in (str, np.str_) else f"{to_plot:.{n_digit}g}"
            text_item = pg.TextItem(text, color=color)
    
            # Get ellipse position and size for offset calculation
            x = self.cat['x'][i]
            y = self.Image.image_data.shape[0] - self.cat['y'][i]  # Flip y to match PyQtGraph convention
            semi_major = self.cat['a'][i]
            semi_minor = self.cat['b'][i]
    
            # Position text slightly offset from the ellipse
            offset = max(semi_major, semi_minor)
            text_item.setPos(x + offset/2, y - offset/2)
    
            font = PyQt5.QtGui.QFont()
            font.setPointSize(15)
            text_item.setFont(font)

            self.Image.ImageView.addItem(text_item)
            self.qtItems_column.append(text_item)
    
    def clear(self) :
        self.clear_ellipses()
        self.clear_column()
    
    def clear_ellipses(self) :
        #qtItems_list = self.Image.ImageView.getView().allChildItems()
        self._vprint('Clearing galaxies...')
        for qtItem in self.qtItems :
            self.Image.ImageView.removeItem(qtItem)
            del qtItem
        self.qtItems.clear()
    
    def clear_column(self) :
        self._vprint('Clearing column labels...')
        for text_item in self.qtItems_column:
            self.Image.ImageView.removeItem(text_item)
            del text_item
        self.qtItems_column.clear()
    
    def clear_selection(self) :
        self.selection_mask[np.full(len(self.cat), True)] = False
        self.selection_regions.clear()
        self.clear()
        self.plot()
    
    def plot_one_object(self, x, y, semi_major, semi_minor, angle, idx, color=None, linewidth=3, marker=None, size=15) :
        if color is None :
            color = self.color
        #make the flip to accomosate pyqtgraph's plotting conventions
        y = self.Image.image_data.shape[0] - y
        angle = -angle
        #####################################################################
        if marker==None or marker=='ellipse' :
            if self.Scatter_widget is None :
                scatter_pos = None
            else :
                scatter_pos = (self.x_axis_cleaned[idx], self.y_axis_cleaned[idx])
            to_plot = SelectableEllipse(x-semi_major/2, y-semi_minor/2, semi_major, semi_minor, idx, self.selection_mask, 
                                        color, linewidth=linewidth, scatter_pos=scatter_pos, 
                                        Scatter_widget=self.Scatter_widget)
            to_plot.setTransformOriginPoint( PyQt5.QtCore.QPointF(x, y) )
            to_plot.setRotation(angle)
        else :
            to_plot = pg.ScatterPlotItem(size=size, symbol=marker)
            color = make_full_color(color)
            if marker=='o' :
                to_plot.setPen( pg.mkPen(color[:4], width=2) )
                to_plot.setBrush( pg.mkBrush(color[:3] + [color[4]]) )
            else :
                # For markers '+', 'x', etc., we ignore the edge/fill distinction and just use the edge color as fill
                to_plot.setPen( pg.mkPen(color[:4], width=0.1) )
                to_plot.setBrush( pg.mkBrush(color[:4]) )
            
            to_plot.setData([x], [y])
        
        self.Image.ImageView.addItem(to_plot)
        return to_plot
    
    def make_selection_panel(self, xy_axes=None) :
        if xy_axes is None :
            xy_axes = []
            xy_axes.append( input('select x axis among: ' + str(self.cat.colnames)) )
            xy_axes.append( input('select y axis among: ' + str(self.cat.colnames)) )
        else :
            x_axis = self.cat[xy_axes[0]]
            y_axis = self.cat[xy_axes[1]]
        self.xy_axes = xy_axes
        
        self.make_mask_naninf(xy_axes)
        
        self.Scatter_widget = SelectableScatter(self)
        #self.Scatter_widget.setTitle('Red sequence')
        
        self.Scatter_widget.setAspectLocked(lock=True, ratio=1)
        self.Scatter_widget.autoRange()
        #self.Scatter_widget.setSizePolicy(pg.QtWidgets.QSizePolicy.Fixed, pg.QtWidgets.QSizePolicy.Expanding)

        if self.Image.ImageView.ui.histogram.isVisible() :
            self.Image.toggle_right_side_bar()

        self.Image.QSplitter.addWidget(self.Scatter_widget)
        
        if xy_axes is not None :
            self.Scatter_widget.setLabel('bottom', xy_axes[0])
            self.Scatter_widget.setLabel('left', xy_axes[1])
        
        #self.selection_mask = np.full(len(self.mag_F444W_cleaned), False)
        self.plot()
    
    def remove_selection_panel(self) :
        self.Scatter_widget.hide()
        del self.Scatter_widget
        self.Scatter_widget = None
        if not self.Image.ImageView.ui.histogram.isVisible() :
            self.Image.toggle_right_side_bar()
    
    def make_image_ROI(self) :
        """
        Creates an ellipse ROI to add elliptic sources to the catalog by drawing them by hand.
        """
        center_y = self.Image.image_data.shape[0]/2
        center_x = self.Image.image_data.shape[1]/2
        self.image_ROI = ellipse_maker_ROI([center_x-200, center_y-100], [400, 200], self.Image.ImageView, self.Image.QMainWindow, self.cat)
        make_handles(self.image_ROI)
        self.Image.ImageView.addItem(self.image_ROI)
        
    def make_selection_ROI(self) :
        """
        Creates a rectangle ROI to select all sources inside of it.
        """
        self.Image.QWidget.cat = self
        self.select_sources = SelectSources(self)
        
    def save_selection_mask(self, path=None) :
        self.selection_mask_path = self.make_path(path, self.path, 'selection_mask.npy')
        np.save(self.selection_mask_path, self.selection_mask)
        self._vprint("Selection mask saved at " + self.selection_mask_path)
        
    def load_selection_mask(self, path=None) :
        self.selection_mask_path = self.make_path(path, self.path, 'selection_mask.npy')
        self.selection_mask = np.load(self.selection_mask_path)
        
    def save_selection_regions(self, path=None) :
        self.selection_regions_path = self.make_path(path, self.Image.image_path, 'selection_regions.npy')
        np.save(self.selection_regions_path, self.selection_regions)
        
    def load_selection_regions(self, path=None, name='selection_regions.npy') :
        self.selection_regions_path = self.make_path(path, self.Image.image_path, name)
        self.selection_regions = np.load(self.selection_regions_path).tolist()
        
        size_y = self.Image.ImageView.image.shape[0]
        for rect_params in self.selection_regions :
            indiv_mask = InRectangle(self.cat['x'], size_y - self.cat['y'], rect_params)
            self.selection_mask[indiv_mask] = True
        
        fig, ax = plt.subplots()
        ax.axis('equal')
        size = max(self.Image.ImageView.image.shape[0], self.Image.ImageView.image.shape[1])
        #ax.invert_yaxis()
        ax.set_ylim([size+2000, -2000])
        ax.set_xlim([-4000, size+4000])
        
        for i, rect_params in enumerate(self.selection_regions) :
            x0, y0, a, b, angle = rect_params
            #x1, y1 = x0, y0
            #x2, y2 = x0 + a*np.cos(angle), y0 + a*np.sin(angle)
            #x3, y3 = x0 + a*np.cos(angle) - b*np.sin(angle),  y0 + a*np.sin(angle) + b*np.cos(angle)
            #x4, y4 = x0 - b*np.sin(angle), y0 + b*np.cos(angle)
            #ax.plot([x1, x2, x3, x4, x1], size_y-np.array([y1, y2, y3, y4, y1]), c='b')
            #ax.axis('equal')
            ax.add_patch( Rectangle((x0, y0), a, b, angle=angle*180/np.pi, alpha=0.4 ))
            ax.text(x0, y0, str(i))
            fig.show()
            plt.pause(0.05)
            
    def make_path(self, path, ref_path, name) :
        if path is None :#and self.ref_path is not None :
            #to_return = os.path.join(os.path.dirname(ref_path), name)
            ref_stem = os.path.splitext(os.path.basename(ref_path))[0]
            to_return = os.path.join(os.path.dirname(ref_path), f"{ref_stem}_{name}")
        elif os.path.isdir(path) :
            to_return = os.path.join(path, name)
        elif os.path.isdir(os.path.dirname(path)) :
            to_return = path
        return to_return
        
        
    def plot_one_galaxy_mpl(self, x, y, a, b, theta, color=[1,1,1], text=None, ax=None, linewidth=1., text_color='white', text_alpha=0.5) :
        edgecolor = list(color).copy()
        edgecolor.append(1)
        facecolor = edgecolor.copy()
        facecolor[-1] = 0
        ellipse = Ellipse( (x, y), a, b, angle=theta, facecolor=facecolor, edgecolor=edgecolor, lw=linewidth )
        if ax is None :
            self.Image.mpl_ax.add_artist(ellipse)
            if text is not None :
                #self.Image.mpl_ax.text(x-1.5*b*np.abs(np.sin(theta)), y-1.5*b*np.abs(np.cos(theta)), text, color=edgecolor[:3], \
                #                 ha='right', va='top')
                offset = 0.85
                theta_modulo = theta%180 * np.pi/180
                if theta_modulo<np.pi/2 :
                    x_text, y_text = x+offset*b*np.abs(np.sin(theta_modulo)), y-offset*b*np.abs(np.cos(theta_modulo))
                    horizontalalignment, verticalalignment = 'left', 'top'
                else :
                    x_text, y_text = x-offset*b*np.abs(np.sin(theta_modulo)), y-offset*b*np.abs(np.cos(theta_modulo))
                    horizontalalignment, verticalalignment = 'right', 'top'
                self.Image.mpl_ax.text( x_text, y_text, text, c=text_color, alpha=1, fontsize=15, \
                                              ha=horizontalalignment, va=verticalalignment, \
                                              bbox=dict(facecolor=edgecolor[:3], alpha=text_alpha, edgecolor='none') )
        else :
            ax.add_artist(ellipse)
            if text is not None :
                offset = 0.85
                theta_modulo = theta%180 * np.pi/180
                if theta_modulo<np.pi/2 :
                    x_text, y_text = x+offset*b*np.abs(np.sin(theta_modulo)), y-offset*b*np.abs(np.cos(theta_modulo))
                    horizontalalignment, verticalalignment = 'left', 'top'
                else :
                    x_text, y_text = x-offset*b*np.abs(np.sin(theta_modulo)), y-offset*b*np.abs(np.cos(theta_modulo))
                    horizontalalignment, verticalalignment = 'right', 'top'
                #ax.text(x_text, y_text, text, color=edgecolor[:3], \
                #        ha=horizontalalignment, va=verticalalignment)
                ax.text( x_text, y_text, text, c=text_color, alpha=1, fontsize=15, \
                         ha=horizontalalignment, va=verticalalignment, \
                         bbox=dict(facecolor=edgecolor[:3], alpha=text_alpha, edgecolor='none') )
    
    def export_to_mult_file(self, file_path=None) :
        if file_path is None :
            file_path = os.path.join(os.path.dirname(self.Image.image_path), 'mult.lenstool')
        
        sub_cat = self.cat[self.selection_mask] if True in self.selection_mask else self.cat
        
        header = "#REFERENCE 0\n## id   RA      Dec        a         b         theta     z         mag\n"
        
        
        theta_colname, z_colname, mag_colname = None, None, None
        
        # Check for theta column
        if 'THETA_WORLD' in sub_cat.colnames :
            theta_colname = 'THETA_WORLD'
        else :
            for name in sub_cat.colnames :
                if 'theta' in name.lower() :
                    theta_colname = name
                    print(f"Using {theta_colname} column in exported catalog, make sure {theta_colname} is relative to world coordinates and not image coordinates!")
                    break
        
        # Check for redshift colum
        for name in ['z', 'z_spec', 'zspec', 'z_phot', 'zphot', 'zb', 'redshift'] :
            colnames_lower = [name.lower() for name in sub_cat.colnames]
            if name in colnames_lower :
                z_colname = sub_cat.colnames[colnames_lower.index(name)]
                break
        
        # Check for magnitude column
        for name in sub_cat.colnames :
            if 'mag' in name.lower() :
                mag_colname = name
                break
        
        with open(file_path, 'w') as f :
            f.write(header)
            for index, row in enumerate(sub_cat) :
                theta = row[theta_colname] if theta_colname is not None else 0.0
                z = row[z_colname] if z_colname is not None else 0.0
                mag = row[mag_colname] if mag_colname is not None else 0.0
                line = (f"{row['id']:<3}  {row['ra']:10.6f}  {row['dec']:10.6f}  "
                        f"{row['a']:8.6f}  {row['b']:8.6f}  {theta:8.6f}  "
                        f"{z:8.6f}  {mag:8.6f}\n")
                f.write(line)
        self._vprint('Selected sources exported at ' + file_path)
                
    
    def export_to_potfile(self, file_path=None, units='pixel', mag_col=None) :
        cat = self.cat[self.selection_mask] if True in self.selection_mask else self.cat
        cat = cat.copy()
        
        if units=='pixel' :
            cat['a'] *= self.Image.pix_deg_scale*3600
            cat['b'] *= self.Image.pix_deg_scale*3600
            self._vprint("Converting pixel units to arcsec")
        elif units=='deg' :
            cat['a'] *= 3600
            cat['b'] *= 3600
            self._vprint("Converting deg units to arcsec")
        else :
            if units!='arcsec' :
                self._vprint("Units not recognized, exporting as is")
        
        if mag_col is None :
            yesno = 'no'
            if self.xy_axes is not None and self.xy_axes[0] is not None :
                yesno = input(f"Use '{self.xy_axes[0]}' as mag column? (y/n)")
            mag_col = self.xy_axes[0] if yesno in['y', 'yes', 'Y', 'Yes'] else None
        while mag_col is None :
            mag_col = input('Select magnitude column to be used in Lenstool potfile (press return directly to skip and populate magnitude column with zeros): ' + str(self.cat.colnames))
            if mag_col not in self.cat.colnames + ['']:
                print("Column name not found in catalog. Please enter a valid column name (or press return to skip and populate magnitude column with zeros).")
                mag_col = None
        
        if mag_col in self.cat.colnames :
            self._vprint(f"Using '{mag_col}' as mag column")
            sort_array = np.argsort(cat[mag_col])
            sorted_cat = cat[sort_array]
        else :
            mag_col = None
            self._vprint("No valid column selected. Creating potfile without magnitude information.")
            sorted_cat = cat.copy()
        
        lines = []
        lines.append('#REFERENCE 0\n')
        lines.append('## id   RA   Dec        a        b        theta     mag       lum\n')
        
        for i, galaxy in enumerate(sorted_cat) :
            mag = galaxy[mag_col] if mag_col is not None else 0.0
            lines.append( '%d %f %f %f %f %f %f 0.\n' % (i+1, galaxy['ra'], galaxy['dec'], galaxy['a'], galaxy['b'], galaxy['theta']-self.Image.orientation, mag) )
        
        if file_path is None :
            if self.path is not None :
                file_path = os.path.join( os.path.dirname(self.path), 'exported_potfile.lenstool')
            else :
                file_path = os.path.join( os.path.dirname(self.Image.image_path), 'exported_potfile.lenstool')
        self._vprint('Exporting selected sources to ' + file_path)
        with open(file_path, 'w') as file:
            file.writelines(lines)
    
    #def transfer_col(self, col_to_transfer) :
    #    if self.Image.imported_cat is not None :
    #        if col_to_transfer in self.Image.imported_cat.cat.colnames :
    #            temp_cat = match_cat2([self.cat, self.Image.imported_cat.cat], keep_all_col=True, fill_in_value=-1)
    #            if col_to_transfer in self.cat.colnames :
    #                col_to_transfer = col_to_transfer + '_CAT2'
    #            self.cat[col_to_transfer] = temp_cat[col_to_transfer]
    #            print('###############\nColumn ' + col_to_transfer + ' added.\n###############')
    #        else :
    #            print(col_to_transfer + ' not found in imported_cat')
    #    else :
    #        print('No imported_cat')
    
    def transfer_col(self, col_to_transfer, which_cat="imported_cat", index=None, source_cat=None, match_radius=0.5, overwrite=False, fill_in_value=np.nan) :
        if source_cat is None :
            if index is not None :
                if self.workspace is not None :
                    source_cat = self.workspace.catalogs[index]
                else :
                    source_cat = None
            elif which_cat == "imported_cat" :
                if self.workspace is not None :
                    source_cat = self.workspace.catalog
                else :
                    source_cat = None
            else :
                source_cat = getattr(self.Image, which_cat, None)
    
        if source_cat is not None :
            if col_to_transfer in source_cat.cat.colnames:
                temp_cat, match_idx = match_cat2([self.cat, source_cat.cat], keep_all_col=True, return_match_idx=True, match_radius=match_radius, fill_in_value=fill_in_value) #, fill_in_value=-1.0
                if col_to_transfer in self.cat.colnames :
                    if overwrite :
                        self.cat.replace_column(col_to_transfer, temp_cat[col_to_transfer])
                    else :
                        col_to_transfer = col_to_transfer + '_CAT2'
                self.cat[col_to_transfer] = temp_cat[col_to_transfer]
                self._vprint(f'###############\nColumn {col_to_transfer} added.\n###############')
                return match_idx
            else:
                self._vprint(f'{col_to_transfer} not found in {which_cat}')
        else :
            self._vprint(f'No {which_cat}')
    
    def export_to_LaTeX(self, columns=[], file_path=None, use_best_fit_value=False, deluxetable=True, blank_str='...') :
        if file_path is None and self.path is not None :
            file_path = os.path.join(os.path.dirname(self.path), 'catalog_latex_table.txt')
        return catalog_to_latex(self.cat, columns=columns, file_path=file_path, use_best_fit_value=use_best_fit_value, deluxetable=deluxetable, blank_str=blank_str)
    
    #def export_thumbnails(self, mask=None, group_images=True) :
    #    if mask is None :
    #        mask = self.selection_mask
    #    print('Function is being built.')
    #    ### TO DO ###







