# libraries
import os
from dotenv import find_dotenv, load_dotenv
import numpy as np

# packages
from utils import (
    clip_raster,
    read_raster,
    write_rgb_raster,
    calculate_nbai,
    calculate_ndwi_file,
    get_raster_frequency_distribution,
    reduce_observations_and_plot_with_peaks,
    create_boolean_raster,
    write_raster,
    convert_raster2vector,
    calculate_area_subdivision,
    slice_vector
)

# environment variables
dotenv_path = find_dotenv()
load_dotenv(dotenv_path)

LANDSAT_FOLDER_PATH = os.getenv("LANDSAT_FOLDER_PATH")
OUTPUT_FOLDER_PATH = os.getenv("OUTPUT_FOLDER_PATH")

def main():

    # input filepaths
    image_id = {}
    
    for folder_name in os.listdir(LANDSAT_FOLDER_PATH):
        folder_date = folder_name.split('_')[3]
        image_id[folder_date] = folder_name

    for date in image_id:
        print(f'{date} : {image_id[date]}')

        
        landsat_folder_path_by_date = f"{LANDSAT_FOLDER_PATH}{image_id[date]}/"
        
        for file in os.listdir(landsat_folder_path_by_date):
            if file[-6:] == 'B2.TIF':
                blue_band_filepath = landsat_folder_path_by_date + file
            elif file[-6:] == 'B3.TIF':
                green_band_filepath = landsat_folder_path_by_date + file
            elif file[-6:] == 'B4.TIF':
                red_band_filepath = landsat_folder_path_by_date + file
            elif file[-6:] == 'B5.TIF':
                nir_band_filepath = landsat_folder_path_by_date + file
            elif file[-6:] == 'B6.TIF':
                mir1_band_filepath = landsat_folder_path_by_date + file
            elif file[-6:] == 'B7.TIF':
                mir2_band_filepath = landsat_folder_path_by_date + file

        clip_mask_filepath = "../data/raw/Limite_curitiba.shp"
        # clip_mask_filepath = "G:/HIDROGRAFIA/HIDRO_BACIAS.shp"
        
        subdivision_mask_filepath = "../data/raw/DIVISA_DE_BAIRROS.shp"
        # subdivision_mask_filepath = "G:/HIDROGRAFIA/HIDRO_SUBBACIAS.shp"

        theme = "curitiba"
        # theme = "hidrografia"
        
        subdivision = "bairros"
        # subdivision = "sub_bacias"
        
        # create output folder path by theme and date
        output_folder_path_by_theme = f"{OUTPUT_FOLDER_PATH}{theme}/"
        if not os.path.exists(output_folder_path_by_theme):
            os.mkdir(output_folder_path_by_theme)
        output_folder_path_by_date = f"{output_folder_path_by_theme}{date}/"
        if not os.path.exists(output_folder_path_by_date):
            os.mkdir(output_folder_path_by_date)

        # output filepaths
        clipped_green_band_filepath = f"{output_folder_path_by_date}{theme}_{date}_G.tif"
        clipped_red_band_filepath = f"{output_folder_path_by_date}{theme}_{date}_R.tif"
        clipped_blue_band_filepath = f"{output_folder_path_by_date}{theme}_{date}_B.tif"
        clipped_nir_band_filepath = f"{output_folder_path_by_date}{theme}_{date}_NIR.tif"
        clipped_mir1_band_filepath = f"{output_folder_path_by_date}{theme}_{date}_MIR1.tif"
        clipped_mir2_band_filepath = f"{output_folder_path_by_date}{theme}_{date}_MIR2.tif"
        clipped_nbai_filepath = f"{output_folder_path_by_date}{theme}_{date}_NBAI.tif"
        clipped_ndwi_filepath = f"{output_folder_path_by_date}{theme}_{date}_NDWI.tif"
        clipped_rgb_filepath = f"{output_folder_path_by_date}{theme}_{date}_RGB.tif"
        clipped_nbai_threshold_filepath = f"{output_folder_path_by_date}{theme}_{date}_NBAI_threshold_chart.png"
        clipped_nbai_boolean_filepath = f"{output_folder_path_by_date}{theme}_{date}_NBAI_boolean.tif"
        clipped_ndwi_boolean_filepath = f"{output_folder_path_by_date}{theme}_{date}_NDWI_boolean.tif"
        clipped_nbai_menos_ndwi_filepath = f"{output_folder_path_by_date}{theme}_{date}_NBAI_menos_NDWI.tif"
        clipped_nbai_menos_ndwi_vector_filepath = f"{output_folder_path_by_date}{theme}_{date}_NBAI_menos_NDWI.gpkg"
        clipped_nbai_menos_ndwi_area_vector_filepath = f"{output_folder_path_by_date}{theme}_{date}_NBAI_menos_NDWI_calculo_{subdivision}.gpkg"
        clipped_nbai_menos_ndwi_bairros_vector_filepath = f"{output_folder_path_by_date}{theme}_{date}_NBAI_menos_NDWI_area_{subdivision}.gpkg"

        # clip bands to Curitiba
        clip_raster(clip_mask_filepath, green_band_filepath, clipped_green_band_filepath)
        clip_raster(clip_mask_filepath, red_band_filepath, clipped_red_band_filepath)
        clip_raster(clip_mask_filepath, blue_band_filepath, clipped_blue_band_filepath)
        clip_raster(clip_mask_filepath, nir_band_filepath, clipped_nir_band_filepath)
        clip_raster(clip_mask_filepath, mir1_band_filepath, clipped_mir1_band_filepath)
        clip_raster(clip_mask_filepath, mir2_band_filepath, clipped_mir2_band_filepath)

        # calculate NBAI
        calculate_nbai(clipped_green_band_filepath, clipped_mir1_band_filepath, clipped_mir2_band_filepath, clipped_nbai_filepath)

        # calculate NDWI
        calculate_ndwi_file(clipped_green_band_filepath, clipped_nir_band_filepath, clipped_ndwi_filepath)

        # create RGB raster
        R_raster_data, _ = read_raster(clipped_red_band_filepath)
        G_raster_data, _ = read_raster(clipped_green_band_filepath)
        B_raster_data, _ = read_raster(clipped_blue_band_filepath)
        NIR_raster_data, NIR_raster_profile = read_raster(clipped_nir_band_filepath)

        write_rgb_raster(B_raster_data, G_raster_data, R_raster_data, NIR_raster_data, NIR_raster_profile, clipped_rgb_filepath)

        nbai_data, nbai_profile = read_raster(clipped_nbai_filepath)

        # get threshold values
        df = get_raster_frequency_distribution(nbai_data, nbai_profile)
        _, valley_between = reduce_observations_and_plot_with_peaks(df,
                                                                    'unique',
                                                                    'counts',
                                                                    decimal_places = 5,
                                                                    method = 'mean',
                                                                    save_path = clipped_nbai_threshold_filepath)
        threshold_value = valley_between['unique'].values[0]

        # create boolean raster
        create_boolean_raster(clipped_nbai_filepath, threshold_value, clipped_nbai_boolean_filepath)
        create_boolean_raster(clipped_ndwi_filepath, 0.0, clipped_ndwi_boolean_filepath)

        # subtract NDWI from NBAI
        nbai_data, nbai_profile = read_raster(clipped_nbai_boolean_filepath)
        ndwi_data, _ = read_raster(clipped_ndwi_boolean_filepath)

        nbai_menos_ndwi = np.where(~np.isnan(nbai_data) & ~np.isnan(ndwi_data), np.nan, nbai_data)
        nbai_menos_ndwi_nodata = np.where(np.isnan(nbai_menos_ndwi), -9999.0, nbai_menos_ndwi)

        write_raster(nbai_menos_ndwi_nodata, nbai_profile, clipped_nbai_menos_ndwi_filepath)

        # convert raster to vector
        convert_raster2vector(clipped_nbai_menos_ndwi_filepath, clipped_nbai_menos_ndwi_vector_filepath)

        # calculate raster area by subdivision
        calculate_area_subdivision(clipped_nbai_menos_ndwi_filepath, subdivision_mask_filepath, clipped_nbai_menos_ndwi_area_vector_filepath)

        # slice NBAI vector by subdivision
        slice_vector(clipped_nbai_menos_ndwi_vector_filepath, clipped_nbai_menos_ndwi_area_vector_filepath, clipped_nbai_menos_ndwi_bairros_vector_filepath)

if __name__ == "__main__":
    main()
