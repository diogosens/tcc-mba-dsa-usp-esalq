import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject
import numpy as np

def diminuir_resolucao_com_dimensao_exata(imagem_referencia_path, imagem_a_processar_path, imagem_saida_path):
    """
    Diminui a resolução de uma imagem (downsampling) para corresponder EXATAMENTE 
    às dimensões, resolução e alinhamento de uma imagem de referência.

    Args:
        imagem_referencia_path (str): Caminho para a imagem com as dimensões e resolução de destino.
        imagem_a_processar_path (str): Caminho para a imagem que será reamostrada.
        imagem_saida_path (str): Caminho onde o arquivo de saída será salvo.
    """
    # 1. Abrir a imagem de referência para obter seus metadados exatos
    with rasterio.open(imagem_referencia_path) as ref:
        target_crs = ref.crs
        target_transform = ref.transform  # A georreferência exata (inclui resolução e posição)
        target_height = ref.height        # A altura exata
        target_width = ref.width          # A largura exata
        
        print(f"--- Imagem de Referência ---")
        print(f"Dimensões de Destino (Largura x Altura): {target_width} x {target_height}")
        print(f"Resolução de Destino (X, Y): {ref.res[0]:.2f}m, {ref.res[1]:.2f}m")

    # 2. Abrir a imagem a ser processada
    with rasterio.open(imagem_a_processar_path) as src:
        print(f"\n--- Imagem a ser Processada (Original) ---")
        print(f"Dimensões Originais (Largura x Altura): {src.width} x {src.height}")
        print(f"Resolução Original (X, Y): {src.res[0]:.2f}m, {src.res[1]:.2f}m")

        # 3. Preparar os metadados para o arquivo de saída
        # Copiamos os metadados da imagem de origem, mas forçamos os da referência
        out_meta = src.meta.copy()
        out_meta.update({
            "crs": target_crs,
            "transform": target_transform,
            "width": target_width,
            "height": target_height,
            "nodata": src.nodata  # Mantém o valor 'NoData' da imagem original
        })
        
        print(f"\n--- Imagem de Saída (Dimensões Forçadas) ---")
        print(f"Dimensões Finais (Largura x Altura): {target_width} x {target_height} pixels")

        # 4. Executar a reamostragem (reprojection)
        with rasterio.open(imagem_saida_path, 'w', **out_meta) as dst:
            # Iterar sobre cada banda da imagem de origem (se houver mais de uma)
            for i in range(1, src.count + 1):
                reproject(
                    source=rasterio.band(src, i),
                    destination=rasterio.band(dst, i),
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=target_transform, # Usa a transformação da referência
                    dst_crs=target_crs,             # Usa o CRS da referência
                    # Método de reamostragem ideal para diminuir a resolução
                    resampling=Resampling.average 
                )
    print(f"\nProcesso concluído! Imagem salva em: {imagem_saida_path}")

# --- Exemplo de como usar a função ---
# Substitua pelos nomes dos seus arquivos
# A imagem de referência deve ser a que tem 1102x688

folder_path = 'C:/Users/diogo/Documents/rasters_preprocessados/20240728/'

ref_img = folder_path + 'lst_curitiba_20240728.tif'  
# A imagem a ser processada é a que tem maior resolução
proc_img = folder_path + 'dem_curitiba_20240728.tif' 
# O arquivo de saída terá exatamente as mesmas dimensões da imagem de referência
out_img_downsampled = folder_path + 'dem_curitiba_downsampled_20240728.tif'

# Chame a função com seus arquivos
diminuir_resolucao_com_dimensao_exata(ref_img, proc_img, out_img_downsampled)