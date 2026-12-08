import numpy as np
import os
import glob
import pyqtgraph as pg
from astropy.table import Table
from PyQt5.QtCore import QRectF

from ...catalog import Catalog
from .utils_multiple_images import import_multiple_images
from ...utils.utils_astro.utils_general import relative_to_world
from ...utils.utils_general.utils_general import find_close_coord



def get_lenstool_file_path(model_dir, name) :
    path_list = glob.glob( os.path.join(model_dir, f"*{name}*.lenstool") )
    if len(path_list)==0 :
        return None
    else :
        if len(path_list)==1 :
            print(f"{name} file found: '" + path_list[0] + "'")
        elif len(path_list)>1 :
            print(f"Several {name} files found: ")
            print(path_list)
            print("Using first item in list: '" + path_list[0] + "'")
        return path_list[0]


def import_sources(self, predicted_sources_path) :
    with open(predicted_sources_path) as file :
        source_lines = file.readlines()[1:]
    sources = Table(names=['id','ra','dec','a','b','theta','z','mag'], dtype=['str', *['float',]*7])
    for line in source_lines :
        sources.add_row(line.split())
    sources['ra'], sources['dec'] = self.relative_to_world(sources['ra'], sources['dec'])
    self.sources = Catalog(sources, Image=self.Image, color=[1.,0.5,0.], ellipticity_units='arcsec', workspace=self.workspace, verbose=self.verbose)


def export_thumbnails(self, group_images=True, square_thumbnails=True, square_size=150, margin=50, distance=200, export_dir=None, boost=True, make_broad_view=True, broad_view_params=None) :
    export_dir = os.path.join(os.path.dirname(self.Image.image_path), 'mult_thumbnails') if export_dir is None else os.path.abspath(os.path.join(export_dir, 'mult_thumbnails'))
    if os.path.isdir( os.path.dirname( os.path.dirname(export_dir) ) ) and not os.path.isdir( os.path.dirname(export_dir) ) :
        os.mkdir(os.path.dirname(export_dir))
    if not os.path.isdir(export_dir) :
        os.mkdir(export_dir)
    
    if not self.Image.boosted and boost :
        self.Image.boost()
    
    if group_images :
        group_list = find_close_coord(self.cat[self.mask()], distance)
    else :
        group_list = [[name] for name in self.cat[self.mask()]['id']]
    
    for group in group_list :
        
        x_array = [self.cat[np.where(self.cat['id']==name)[0][0]]['x'] for name in group]
        y_array = [self.cat[np.where(self.cat['id']==name)[0][0]]['y'] for name in group]
        
        x_pix = (np.max(x_array) + np.min(x_array)) / 2
        y_pix = (np.max(y_array) + np.min(y_array)) / 2
        
        half_side = square_size // 2
        
        x_min = round( max( min( np.min(x_array) - margin, x_pix - half_side ), 0) )
        x_max = round( min( max( np.max(x_array) + margin, x_pix + half_side ), self.Image.image_data.shape[1]) )
        y_min = round( max( min( np.min(y_array) - margin, y_pix - half_side ), 0) )
        y_max = round( min( max( np.max(y_array) + margin, y_pix + half_side ), self.Image.image_data.shape[0]) )
        
        #if square_thumbnails :
        x_side_size = x_max - x_min
        y_side_size = y_max - y_min
        demi_taille_unique = round( max(x_side_size, y_side_size)/2 )
        if x_side_size!=y_side_size :
            x_pix = round( (x_max + x_min)/2 )
            y_pix = round( (y_max + y_min)/2 )
            x_min = x_pix - demi_taille_unique
            x_max = x_pix + demi_taille_unique
            y_min = y_pix - demi_taille_unique
            y_max = y_pix + demi_taille_unique
        
        zoom_rect = QRectF(x_min, self.Image.image_data.shape[0] - y_max, demi_taille_unique*2, demi_taille_unique*2)
        self.Image.ImageView.getView().setRange(zoom_rect)        
        
        
        thumbnail_path = os.path.join( export_dir, 'mult_' + group[0] + '.png' )
        print('Creating ' + thumbnail_path)
        exporter = pg.exporters.ImageExporter(self.Image.ImageView.view)
        exporter.export(thumbnail_path)
        print('Done')
        
    
    ##### Adding broad view #####
    if make_broad_view :
        # broad_view_params = [ [x_min, x_max], [y_min, y_max] ]
        if broad_view_params is not None :
            x = broad_view_params[0][0]
            y = self.Image.image_data.shape[0] - broad_view_params[1][1]
            x_width = broad_view_params[0][1]-broad_view_params[0][0]
            y_width = broad_view_params[1][1]-broad_view_params[1][0]
            zoom_rect = QRectF(x, y, x_width, y_width)
        else :
            zoom_rect = QRectF(0, 0, self.Image.image_data.shape[1], self.Image.image_data.shape[0])
        self.Image.ImageView.getView().setRange(zoom_rect)        
        
        broadview_filename = 'broadview'
        for name in self.which :
            broadview_filename += '_' + name
        broadview_path = os.path.join( export_dir, broadview_filename + '.png' )
        print('Creating ' + broadview_path)
        exporter = pg.exporters.ImageExporter(self.Image.ImageView.view)
        exporter.export(broadview_path)
        print('Done')
    ##############################


class curves :
    def __init__(self, curves_dir, LensModel, Image, which_critcaus='critical', join=False, size=2) :
        self.dir = curves_dir
        self.paths = glob.glob(os.path.join(curves_dir, "*.dat"))
        self.LensModel = LensModel
        self.Image = Image
        self.size = size
        
        self.qtItems = {}
        for name in LensModel.broad_families :
            self.qtItems[name] = None
        
        self.coords = {}
        for name in LensModel.broad_families :
            curve_mask = np.array([name in os.path.basename(path) for path in self.paths])
            if True in curve_mask :
                lines = []
                for curve_path in np.array(self.paths)[curve_mask] :
                    file = open(curve_path, 'r')
                    all_lines = file.readlines()
                    lines += all_lines[1:]
                
                ra_ref = float( all_lines[0].split()[-2] )
                dec_ref = float( all_lines[0].split()[-1] )
                
                if which_critcaus=='critical' :
                    delta_ra = np.array( [ float( lines[i].split()[1] ) for i in range(len(lines)) ] )
                    delta_dec = np.array( [ float( lines[i].split()[2] ) for i in range(len(lines)) ] )
                    ra, dec = relative_to_world(delta_ra, delta_dec, (ra_ref, dec_ref))
                    x, y = Image.world_to_image(ra, dec)
                    
                    y = Image.image_data.shape[0] - y
                    
                    shorten_indices = np.linspace(0, len(x) - 1, 10000, dtype=int)
                    x = x[shorten_indices]
                    y = y[shorten_indices]
                    
                    #if join :
                    #    x, y = rearrange_points(x, y)
                         
                if which_critcaus=='caustic' :
                    delta_ra = np.array( [ float( lines[i].split()[3] ) for i in range(len(lines)) ] )
                    delta_dec = np.array( [ float( lines[i].split()[4] ) for i in range(len(lines)) ] )
                    ra, dec = relative_to_world(delta_ra, delta_dec, (ra_ref, dec_ref))
                    x, y = Image.world_to_image(ra, dec)
                    
                    y = Image.image_data.shape[0] - y
                    
                    shorten_indices = np.linspace(0, len(x) - 1, 10000, dtype=int)
                    x = x[shorten_indices]
                    y = y[shorten_indices]
                    
                    #if join :
                    #    x, y = rearrange_points(x, y)
                
                self.coords[name] = (x, y)
        
    def plot(self) :
        self.clear()
        for name in self.LensModel.which :
            color = np.round(self.LensModel.mult_colors(saturation=self.LensModel.saturation)[name]*255).astype(int)
            color[3] = 255
            
            x, y = self.coords[name]
            
            scatter = pg.ScatterPlotItem(x, y, pen=None, brush=pg.mkBrush(color), size=self.size)
            self.qtItems[name] = scatter
            self.Image.ImageView.addItem(scatter)
            
    def clear(self) :
        for name, qtItem in self.qtItems.items() :
            if qtItem is not None :
                self.Image.ImageView.removeItem(qtItem)
                self.qtItems[name] = None



def import_lenstool_files(self) :
    if self.arclets is None :
        arclets_path_list = glob.glob( os.path.join(self.model_dir, "*arclet*.lenstool") )
        if len(arclets_path_list)==1 :
            arclets_path = arclets_path_list[0]
            print(f"{os.path.basename(arclets_path)} found and used as arclets.")
            import_multiple_images(self, arclets_path, AttrName='arclets', ellipticity_units='pixel')
                
    if self.images is None :
        predicted_images_path = os.path.join(self.model_dir, 'image.dat')
        if os.path.isfile(predicted_images_path) :
            import_multiple_images(self, predicted_images_path, AttrName='images', ellipticity_units='pixel')
            import_multiple_images(self, predicted_images_path, AttrName='images_filtered', ellipticity_units='pixel')
            self.filter_image()
    
    if self.curves is None :
        curves_dir = os.path.join(self.model_dir, 'curves')
        if os.path.isdir(curves_dir) :
            self.curves = curves(curves_dir, self, self.Image, which_critcaus='critical', join=False, size=2)
    
    if self.sources is None and self.reference is not None :
        predicted_sources_path = os.path.join(self.model_dir, 'source.dat')
        if os.path.isfile(predicted_sources_path) :
            import_sources(self, predicted_sources_path)

