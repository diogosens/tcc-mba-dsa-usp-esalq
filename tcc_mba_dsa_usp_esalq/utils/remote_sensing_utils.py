# libraries

import geopandas as gpd
import os
import rasterio
from rasterio.mask import mask
from rasterio.features import shapes
from shapely.geometry import mapping
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from rasterstats import zonal_stats

#functions

def calculate_area_subdivision(raster_path, input_shapefile_path, output_shapefile_path):

    subdivision = gpd.read_file(input_shapefile_path)

    with rasterio.open(raster_path) as src:
        # transform = src.transform
        crs = src.crs
        pixel_size_x, pixel_size_y = src.res  # Tamanho do pixel em x e y

    # shapefile and raster in the same coordinate system
    subdivision = subdivision.to_crs(crs)

    # counting pixels
    stats = zonal_stats(subdivision, raster_path, stats=['count'])

    # add to GeoDataFrame
    for i, stat in enumerate(stats):
        subdivision.at[i, 'count'] = stat['count']

    # calculating area
    area_pixel = abs(pixel_size_x * pixel_size_y)
    subdivision['total_area'] = round(subdivision.geometry.area, 4)
    subdivision['clc_area'] = subdivision['count'] * area_pixel
    subdivision['%_clc_area'] = round(subdivision['clc_area'] / subdivision['total_area'] * 100, 2)

    # save new vector file
    subdivision.to_file(output_shapefile_path, driver='GPKG')

def calculate_boolean_raster(raster_value, threshold_value):
    boolean_raster = (raster_value > threshold_value).astype(int)
    return boolean_raster

def calculate_land_surface_temperature(toa_brightness_temperature, total_emissivity, wavelength_emitted_radiance):

    planck_constant = 6.626 * 10**(-34)
    light_speed = 2.998 * 10**8
    boltzmann_constant = 1.38 * 10**(-23)
    
    land_surface_temperature = (toa_brightness_temperature /
                               (1 + (wavelength_emitted_radiance * boltzmann_constant / planck_constant / light_speed)
                                * np.log(total_emissivity))
                               )
    return land_surface_temperature

def calculate_nbai(G_band_filepath, SWIR1_band_filepath, SWIR2_band_filepath, output_filepath):
    
    G_raster_data, G_raster_profile = read_raster(G_band_filepath)
    MIR1_raster_data, MIR1_raster_profile = read_raster(SWIR1_band_filepath)
    MIR2_raster_data, MIR2_raster_profile = read_raster(SWIR2_band_filepath)

    # no data to nan
    G_raster_data_nan = np.where(G_raster_data == G_raster_profile['nodata'], np.nan, G_raster_data)
    MIR1_raster_data_nan = np.where(MIR1_raster_data == MIR1_raster_profile['nodata'], np.nan, MIR1_raster_data)
    MIR2_raster_data_nan = np.where(MIR2_raster_data == MIR2_raster_profile['nodata'], np.nan, MIR2_raster_data)
    
    # calculate NBAI
    numerator = MIR2_raster_data_nan - np.divide(MIR1_raster_data_nan, G_raster_data_nan, where = G_raster_data_nan !=0)
    denominator = MIR2_raster_data_nan + np.divide(MIR1_raster_data_nan, G_raster_data_nan, where = G_raster_data_nan !=0)
    nbai = np.divide(numerator, denominator, where = denominator !=0)

    # set NBAI profile
    nbai_profile = G_raster_profile.copy()
    nbai_profile['nodata'] = -9999.0
    nbai_profile['dtype'] = nbai.dtype
    nbai_nodata = np.where(np.isnan(nbai), -9999.0, nbai)
    
    write_raster(nbai_nodata, nbai_profile, output_filepath)

def calculate_ndvi(red_band_raster_data, nir_band_raster_data):
    ndvi = np.divide((nir_band_raster_data.astype('float32') - red_band_raster_data.astype('float32')),
                     (nir_band_raster_data.astype('float32') + red_band_raster_data.astype('float32')),
                     where=(nir_band_raster_data + red_band_raster_data)!=0)
    return ndvi

def calculate_ndwi(green_band_raster_data, nir_band_raster_data):
    ndwi = np.divide((green_band_raster_data - nir_band_raster_data), (green_band_raster_data + nir_band_raster_data),
                     where=(green_band_raster_data + nir_band_raster_data)!=0)
    return ndwi

def calculate_ndwi_file(G_band_filepath, NIR_band_filepath, output_filepath):

    G_raster_data, G_raster_profile = read_raster(G_band_filepath)
    NIR_raster_data, NIR_raster_profile = read_raster(NIR_band_filepath)

    # no data to nan
    G_raster_data_nan = np.where(G_raster_data == G_raster_profile['nodata'], np.nan, G_raster_data)
    NIR_raster_data_nan = np.where(NIR_raster_data == NIR_raster_profile['nodata'], np.nan, NIR_raster_data)

    # calculate NDWI
    ndwi = (G_raster_data_nan - NIR_raster_data_nan) / (G_raster_data_nan + NIR_raster_data_nan)

    # set NDWI profile
    ndwi_profile = NIR_raster_profile.copy()
    ndwi_profile['nodata'] = -9999.0
    ndwi_profile['dtype'] = ndwi.dtype
    ndwi_nodata = np.where(np.isnan(ndwi), -9999.0, ndwi)
    
    write_raster(ndwi_nodata, ndwi_profile, output_filepath)

def calculate_proportion_vegetation(ndvi, ndvi_soil, ndvi_vegetation):
    proportion_vegetation = (ndvi - ndvi_soil) / (ndvi_vegetation - ndvi_soil)**2
    return proportion_vegetation

def calculate_toa_spectral_radiance(raster_data, radiance_mult_factor, randiance_add_factor):
    toa_spectral_radiance = radiance_mult_factor * raster_data + randiance_add_factor
    return toa_spectral_radiance

def calculate_toa_brightness_temperature(toa_thermal_spectral_radiance, thermal_conversion_constant_1, thermal_conversion_constant_2):
    toa_brightness_temperature = thermal_conversion_constant_2 / np.log((thermal_conversion_constant_1 / toa_thermal_spectral_radiance) + 1)
    return toa_brightness_temperature

def calculate_total_emissivity(proportion_vegetation, soil_emissivity, vegetation_emissivity, geometric_factor):
    roughness_factor = (1 - soil_emissivity) * vegetation_emissivity * geometric_factor * (1 - proportion_vegetation)
    total_emissivity = vegetation_emissivity * proportion_vegetation + soil_emissivity * (1 - proportion_vegetation) + roughness_factor
    return total_emissivity

def clip_raster(mask_filepath, input_filepath, output_filepath, save=True):

    # Abrir o shapefile usando geopandas
    shapefile = gpd.read_file(mask_filepath)
    
    # Abrir o raster e verificar as projeções
    with rasterio.open(input_filepath) as src:
        raster_crs = src.crs
    
        # Verificar se a projeção do shapefile corresponde à do raster
        if shapefile.crs != raster_crs:
            shapefile = shapefile.to_crs(raster_crs)
    
        # Obter as geometrias do shapefile
        shapes = [mapping(geom) for geom in shapefile.geometry]
    
        # Recortar o raster usando as geometrias do shapefile
        out_image, out_transform = mask(src, shapes, crop=True, nodata=src.nodata)
        out_meta = src.meta.copy()
        
        # Atualizar a metadata do raster de saída, incluindo o dtype
        out_meta.update({
            "driver": "GTiff",
            "height": out_image.shape[1],
            "width": out_image.shape[2],
            "transform": out_transform,
            "dtype": src.dtypes[0],
            "compress": "none"
        })
    if save:
        # Salvar o raster recortado no arquivo de saída
        with rasterio.open(output_filepath, "w", **out_meta) as dest:
            dest.write(out_image)
    else:
        return out_image[0], out_meta

def convert_raster2vector(raster_path, vector_file_path):
    # Carregar o raster
    with rasterio.open(raster_path) as src:
        # Ler a primeira banda
        image = src.read(1)
        
        # Criar uma máscara para valores não-nulos
        mask = image != src.nodata  # Máscara para pixels não nulos
        
        # Converter a imagem para um tipo de dado compatível
        if image.dtype not in [np.int16, np.int32, np.uint8, np.uint16, np.float32]:
            image = image.astype(np.float32)
        
        # Transformar pixels da máscara em polígonos
        results = (
            {'properties': {'raster_val': v}, 'geometry': s}
            for i, (s, v) in enumerate(
                shapes(image, mask=mask, transform=src.transform))
        )
    
        # Converter para GeoDataFrame
        geoms = list(results)
        gdf = gpd.GeoDataFrame.from_features(geoms)
    
        # Atribuir o CRS do raster ao GeoDataFrame
        gdf.set_crs(src.crs, inplace=True)
    
    # Salvar o resultado como um shapefile
    gdf.to_file(vector_file_path, driver='GPKG')

def create_boolean_raster(raster_filepath, threshold_value, output_filepath):
    
    raster_data, raster_profile = read_raster(raster_filepath)
    raster_nan = nodata2nan(raster_data, raster_profile)
    raster_boolean = np.where(np.isnan(raster_nan), raster_nan, np.where(raster_nan > threshold_value, 1, np.nan))

    raster_boolean_data = nan2nodata(raster_boolean, raster_profile['nodata'])
    write_raster(raster_boolean_data, raster_profile, output_filepath)

def find_peaks_and_valley_between_two_largest_peaks(df, x_column, y_column):
    """
    Encontra os dois maiores picos (máximos locais) e o vale (mínimo local) entre eles.
    """
    peaks, _ = find_peaks(df[y_column])
    
    if len(peaks) >= 2:
        sorted_peaks = df.iloc[peaks].nlargest(2, y_column)
        
        valleys, _ = find_peaks(-df[y_column])
        lower_peak_x = sorted_peaks[x_column].min()
        upper_peak_x = sorted_peaks[x_column].max()

        valley_in_between = df.loc[(df[x_column] > lower_peak_x) & (df[x_column] < upper_peak_x)].nsmallest(1, y_column)
        
        return sorted_peaks, valley_in_between if not valley_in_between.empty else None
    else:
        return None, None

def get_raster_frequency_distribution(raster_data, raster_profile, rounding_value=5):
    raster_data = np.where(raster_data == raster_profile['nodata'], np.nan, raster_data)
    unique, counts = np.unique(raster_data.round(rounding_value), return_counts=True)
    df = pd.DataFrame({'unique' : unique, 'counts' : counts})
    df.dropna(inplace = True)
    return df

def nan2nodata(raster_nan, raster_nodata):
    raster_data = np.where(raster_nan == np.nan, raster_nodata, raster_nan)
    return raster_data

def nodata2nan(raster_data, raster_profile):
    raster_nan = np.where(raster_data == raster_profile['nodata'], np.nan, raster_data)
    return raster_nan

def normalize_min_max_raster(input_raster_filepath, output_raster_filepath):

    raster_data, raster_profile = read_raster(input_raster_filepath)

    raster_nodata2nan = np.where(raster_data == raster_profile['nodata'], np.nan, raster_data)
    raster_min = np.nanmin(raster_nodata2nan)
    raster_max = np.nanmax(raster_nodata2nan)
    normalized_raster = (raster_nodata2nan - raster_min) / (raster_max - raster_min)
    new_nodata = -9999.0

    raster_nan2nodata = np.where(np.isnan(normalized_raster), new_nodata, normalized_raster)
    curitiba_green_normalized_raster_profile = raster_profile
    curitiba_green_normalized_raster_profile['nodata'] = new_nodata
    curitiba_green_normalized_raster_profile['dtype'] = raster_nan2nodata.dtype

    write_raster(raster_nan2nodata, curitiba_green_normalized_raster_profile, output_raster_filepath)

def parse_landsat_metadata(metadata_lines):
    metadata_dict = {}
    stack = [metadata_dict]
    for line in metadata_lines:
        stripped_line = line.strip()

        if stripped_line.startswith("GROUP = "):
            group_name = stripped_line.split(" = ")[1]
            new_group = {}
            stack[-1][group_name] = new_group
            stack.append(new_group)
        elif stripped_line.startswith("END_GROUP"):
            stack.pop()
        elif " = " in stripped_line:
            key, value = stripped_line.split(" = ", 1)
            try:
                # Tenta converter números para seus tipos adequados
                value = int(value)
            except ValueError:
                try:
                    value = float(value)
                except ValueError:
                    value = value.strip().strip('"')
            stack[-1][key.strip()] = value

    return metadata_dict

def read_raster(input_raster_path):
    with rasterio.open(input_raster_path) as src:
        raster_data = src.read(1)
        raster_profile = src.profile
    src.close()
    return raster_data, raster_profile

def reduce_observations_and_plot_with_peaks(df, x_column, y_column, decimal_places=2, method='mean', save_path=None):
    """
    Reduz o número de observações, remove outliers e encontra picos e vales.
    """
    df_filtered = remove_outliers(df, y_column).copy()
    df_filtered['rounded_x'] = df_filtered[x_column].round(decimal_places)

    if method == 'mean':
        reduced_df = df_filtered.groupby('rounded_x', as_index=False)[y_column].mean()
    elif method == 'median':
        reduced_df = df_filtered.groupby('rounded_x', as_index=False)[y_column].median()

    reduced_df.columns = [x_column, f'{method}_{y_column}']

    peak_vals, valley_between = find_peaks_and_valley_between_two_largest_peaks(reduced_df, x_column, f'{method}_{y_column}')

    # Criar o gráfico
    plt.figure(figsize=(10, 6))
    plt.plot(reduced_df[x_column], reduced_df[f'{method}_{y_column}'], label=f'Reduzido e Suavizado ({method.capitalize()})', color='blue')

    # Marcar os dois maiores picos
    if peak_vals is not None:
        plt.plot(peak_vals[x_column], peak_vals[f'{method}_{y_column}'], 'ro', label='Picos')
        for _, row in peak_vals.iterrows():
            plt.text(row[x_column], row[f'{method}_{y_column}'] + 0.1, 
                     f'{row[f"{method}_{y_column}"]:.2f}',
                     color='red', fontsize=10, ha='center', va='bottom',
                     bbox=dict(facecolor='lightgrey', edgecolor='none', boxstyle='round,pad=0.3'))

    # Marcar o vale entre os dois maiores picos e destacar com uma linha vertical
    if valley_between is not None:
        plt.plot(valley_between[x_column], valley_between[f'{method}_{y_column}'], 'go', label='Vale')
        plt.axvline(x=valley_between[x_column].values[0], color='green', linestyle='--', label=f'Vale em {valley_between[x_column].values[0]:.2f}')
        plt.text(valley_between[x_column].values[0], valley_between[f'{method}_{y_column}'].values[0] + 0.1,  
                 f'{valley_between[f"{method}_{y_column}"].values[0]:.2f}',
                 color='green', fontsize=10, ha='center', va='bottom',
                 bbox=dict(facecolor='lightgrey', edgecolor='none', boxstyle='round,pad=0.3'))

    # Configurações do gráfico
    plt.xlabel(x_column)
    plt.ylabel(y_column)
    plt.title(f'Redução, Suavização e Identificação de Picos/Vales ({method.capitalize()})')
    plt.legend()
    plt.grid(True)

    # Salvar o gráfico como PNG se o caminho for fornecido
    if save_path:
        plt.savefig(save_path, format='png', dpi=300)
    
    # Mostrar o gráfico
    plt.show()

    return peak_vals, valley_between

def remove_outliers(df, column, threshold=3):
    """
    Remove valores discrepantes (outliers) com base no critério de Z-score.
    """
    mean_val = df[column].mean()
    std_dev = df[column].std()
    z_scores = (df[column] - mean_val) / std_dev
    return df[np.abs(z_scores) < threshold]

def save_raster_file(output_root_path, image_date, index_name, raster_data, raster_profile, shapefile_file_path):

    # saving full raster
    
    output_file_path = output_root_path + f'{index_name}_{image_date}.tif'
    write_raster(raster_data, raster_profile, output_file_path)
    print(f'{index_name.upper()} raster created.')

    # clipping raster

    output_clipped_file_path = output_root_path + f'{index_name}_curitiba_{image_date}.tif'
    clip_raster(shapefile_file_path, output_file_path, output_clipped_file_path)
    os.remove(output_file_path)

def save_rgb_raster_file(output_root_path, image_date, blue_raster_data, green_raster_data, red_raster_data, nir_raster_data, raster_profile, shapefile_file_path):

    # saving full raster
    
    output_file_path = output_root_path + f'tci_{image_date}.tif'
    write_rgb_raster(blue_raster_data, green_raster_data, red_raster_data, nir_raster_data, raster_profile, output_file_path)
    print(f'TCI raster created.')

    # clipping raster

    output_clipped_file_path = output_root_path + f'tci_curitiba_{image_date}.tif'
    clip_raster(shapefile_file_path, output_file_path, output_clipped_file_path)
    os.remove(output_file_path)
    
def scale_raster(raster_data, raster_profile):

    raster = np.where(raster_data == raster_profile['nodata'], np.nan, raster_data)
    scaled_raster = (raster - np.nanmin(raster)) / (np.nanmax(raster) - np.nanmin(raster))
    scaled_raster = np.where(np.isnan(scaled_raster), raster_profile['nodata'], scaled_raster)
    
    return scaled_raster

def slice_vector(shapefile_original_path, shapefile_mascara_path, output_shapefile_path):

    shapefile_original = gpd.read_file(shapefile_original_path)
    shapefile_mascara = gpd.read_file(shapefile_mascara_path)

    # both vectors with the same coordinate system
    if shapefile_original.crs != shapefile_mascara.crs:
        shapefile_original = shapefile_original.to_crs(shapefile_mascara.crs)

    shapefile_dissolvido = shapefile_original.dissolve()
    
    # slice vector
    shapefile_cortado = gpd.overlay(shapefile_dissolvido, shapefile_mascara, how='intersection')

    # save resulting shapefile
    shapefile_cortado.to_file(output_shapefile_path, driver='GPKG')

def write_raster(raster_data, raster_profile, output_raster_path):
    with rasterio.open(output_raster_path, 'w', **raster_profile) as dst:
        dst.write(raster_data, 1)

def write_rgb_raster(blue_raster_data, green_raster_data, red_raster_data, nir_raster_data, raster_profile, output_raster_path):

    # change to multichannel
    
    raster_profile['count'] = 4
    
    with rasterio.open(output_raster_path, 'w', **raster_profile) as dst:
        dst.write(red_raster_data, 1)
        dst.write(green_raster_data, 2)
        dst.write(blue_raster_data, 3)
        dst.write(nir_raster_data, 4)
