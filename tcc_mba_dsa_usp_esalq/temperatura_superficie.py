# libraries

from datetime import datetime, time
import numpy as np
import os
from dotenv import find_dotenv, load_dotenv

# packages

from utils import (
    read_raster,
    calculate_ndwi,
    write_raster,
    scale_raster,
    save_raster_file,
    save_rgb_raster_file,
    calculate_toa_spectral_radiance,
    calculate_toa_brightness_temperature,
    calculate_ndvi,
    calculate_ndwi,
    calculate_boolean_raster,
    calculate_proportion_vegetation,
    calculate_total_emissivity,
    calculate_land_surface_temperature,
    parse_landsat_metadata,
    read_txt_file
)

# environment variables

dotenv_path = find_dotenv()
load_dotenv(dotenv_path)

ROOT_PATH = os.getenv("ROOT_PATH")
OUTPUT_ROOT_PATH = os.getenv("OUTPUT_ROOT_PATH")
MASK_FILE_PATH = os.getenv("MASK_FILE_PATH")

# functions

def calculate_landsat_lst(
    metadata_file_path,
    b02_raster_path,
    b03_raster_path,
    b04_raster_path,
    b05_raster_path,
    b10_raster_path,
    image_date,
    output_root_path,
    mask_file_path
    ):

    # reading metadatas
    
    metadata_lines = read_txt_file(metadata_file_path)
    metadata_dict = parse_landsat_metadata(metadata_lines)
    
    radiance_mult_factor = metadata_dict['LANDSAT_METADATA_FILE']['LEVEL1_RADIOMETRIC_RESCALING']['RADIANCE_MULT_BAND_10']
    randiance_add_factor = metadata_dict['LANDSAT_METADATA_FILE']['LEVEL1_RADIOMETRIC_RESCALING']['RADIANCE_ADD_BAND_10']
    thermal_conversion_constant_1 = metadata_dict['LANDSAT_METADATA_FILE']['LEVEL1_THERMAL_CONSTANTS']['K1_CONSTANT_BAND_10']
    thermal_conversion_constant_2 = metadata_dict['LANDSAT_METADATA_FILE']['LEVEL1_THERMAL_CONSTANTS']['K2_CONSTANT_BAND_10']

    date_acquired = metadata_dict['LANDSAT_METADATA_FILE']['IMAGE_ATTRIBUTES']['DATE_ACQUIRED']
    scene_center_time = metadata_dict['LANDSAT_METADATA_FILE']['IMAGE_ATTRIBUTES']['SCENE_CENTER_TIME']
    scene_center_time_truncated = scene_center_time[:-2] + 'Z'
    scene_datetime = datetime.strptime(date_acquired + 'T' + scene_center_time_truncated,'%Y-%m-%dT%H:%M:%S.%fZ')

    if scene_datetime.time() > time(12, 0): # selecting day scenes
    
        # reading raster files

        blue_band_raster_data, _ = read_raster(b02_raster_path)
        green_band_raster_data, _ = read_raster(b03_raster_path)
        red_band_raster_data, _ = read_raster(b04_raster_path)
        nir_band_raster_data, _ = read_raster(b05_raster_path)
        tir_band_raster_data, tir_band_raster_profile = read_raster(b10_raster_path)

        # change zero do NAN in OLI images

        blue_band_raster_data = np.where(blue_band_raster_data == 0, np.nan, blue_band_raster_data)
        green_band_raster_data = np.where(green_band_raster_data == 0, np.nan, green_band_raster_data)
        red_band_raster_data = np.where(red_band_raster_data == 0, np.nan, red_band_raster_data)
        nir_band_raster_data = np.where(nir_band_raster_data == 0, np.nan, nir_band_raster_data)
        
        # change pixel data type and no data in raster profile
        
        tir_band_raster_profile['dtype'] = 'float64'
        tir_band_raster_profile['nodata'] = -9999.0

        # calculating ndvi, ndvi_boolean, ndwi, ndwi_boolean, pv, and total emissivity
        
        ndvi = calculate_ndvi(red_band_raster_data, nir_band_raster_data)
        ndvi_boolean = calculate_boolean_raster(ndvi, 0.3)
        ndwi = calculate_ndwi(green_band_raster_data, nir_band_raster_data)
        ndwi_boolean = calculate_boolean_raster(ndwi, 0)
        proportion_vegetation = calculate_proportion_vegetation(ndvi, ndvi_soil = 0.2, ndvi_vegetation = 0.5)
        total_emissivity = calculate_total_emissivity(
                                            proportion_vegetation,
                                            soil_emissivity = 0.964,
                                            vegetation_emissivity = 0.984,
                                            geometric_factor = 0.5
                                            )
        
        # calculating brightness temperature
        
        toa_thermal_spectral_radiance = calculate_toa_spectral_radiance(
                                            tir_band_raster_data,
                                            radiance_mult_factor,
                                            randiance_add_factor
                                            )
        
        toa_brightness_temperature = calculate_toa_brightness_temperature(
                                            toa_thermal_spectral_radiance,
                                            thermal_conversion_constant_1,
                                            thermal_conversion_constant_2
                                            )
        
        # calculating land surface temperature
        
        wavelength_emitted_radiance = 10.895 * 10**(-6)
        land_surface_temperature = calculate_land_surface_temperature(
                                            toa_brightness_temperature,
                                            total_emissivity,
                                            wavelength_emitted_radiance
                                            )
        
        land_surface_temperature_celsius = land_surface_temperature - 273.15

        # saving index rasters as files
        
        save_raster_file(output_root_path, image_date, 'ndvi', ndvi, tir_band_raster_profile, mask_file_path)
        save_raster_file(output_root_path, image_date, 'ndvi_boolean', ndvi_boolean, tir_band_raster_profile, mask_file_path)
        save_raster_file(output_root_path, image_date, 'ndwi', ndwi, tir_band_raster_profile, mask_file_path)
        save_raster_file(output_root_path, image_date, 'ndwi_boolean', ndwi_boolean, tir_band_raster_profile, mask_file_path)
        save_raster_file(output_root_path, image_date, 'lst', land_surface_temperature_celsius, tir_band_raster_profile, mask_file_path)

        # saving TCI image

        save_rgb_raster_file(
            output_root_path,
            image_date,
            blue_band_raster_data,
            green_band_raster_data,
            red_band_raster_data,
            nir_band_raster_data,
            tir_band_raster_profile,
            mask_file_path)
        
        # scaling Curitiba lst

        lst_curitiba_filepath = output_root_path + f'lst_curitiba_{image_date}.tif'
        scaled_lst_curitiba_filepath = output_root_path + f'scaled_lst_curitiba_{image_date}.tif'
    
        lst_curitiba_raster_data, lst_curitiba_raster_profile = read_raster(lst_curitiba_filepath)
        
        scaled_lst_curitiba_raster_data = scale_raster(lst_curitiba_raster_data, lst_curitiba_raster_profile)
        write_raster(scaled_lst_curitiba_raster_data, lst_curitiba_raster_profile, scaled_lst_curitiba_filepath)
        print('Scaled LST raster created.')    

# calling the main function

def main():
    
    i = 1

    for folder in os.listdir(ROOT_PATH):
        
        print(i)
        print(folder)
        
        if folder[5:7] == 'L1':
            for file in os.listdir(ROOT_PATH + folder):
                if '_' in file:
                    if file.split('_')[-1] == 'MTL.txt':
                        image_date = file.split('_')[3]
                        metadata_file_path = ROOT_PATH + folder + '/' + file
                    if file.split('_')[-1] == 'B2.TIF':
                        b02_raster_path = ROOT_PATH + folder + '/' + file
                    if file.split('_')[-1] == 'B3.TIF':
                        b03_raster_path = ROOT_PATH + folder + '/' + file
                    if file.split('_')[-1] == 'B4.TIF':
                        b04_raster_path = ROOT_PATH + folder + '/' + file
                    if file.split('_')[-1] == 'B5.TIF':
                        b05_raster_path = ROOT_PATH + folder + '/' + file
                    if file.split('_')[-1] == 'B10.TIF':
                        b10_raster_path = ROOT_PATH + folder + '/' + file
            
            calculate_landsat_lst(
                metadata_file_path,
                b02_raster_path,
                b03_raster_path,
                b04_raster_path,
                b05_raster_path,
                b10_raster_path,
                image_date,
                OUTPUT_ROOT_PATH,
                MASK_FILE_PATH
                )

        i = i + 1

if __name__ == '__main__':
    main()
