import rasterio
import numpy as np
import os
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
import tensorflow as tf
from tensorflow import keras
from keras.layers import Input, Dense
from keras.models import Model
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from dotenv import find_dotenv, load_dotenv

# environment variables
dotenv_path = find_dotenv()
load_dotenv(dotenv_path)

AUTOENCODER_FOLDER_PATH = os.getenv("AUTOENCODER_FOLDER_PATH")

# --- 1. CONFIGURAÇÃO E CARREGAMENTO DOS DADOS ---

# Lista dos arquivos de imagem de entrada

folder_path = AUTOENCODER_FOLDER_PATH
file_paths = [
    # folder_path + 'dem_curitiba_downsampled_20240728.tif',
    folder_path + 'lst_curitiba_20240728.tif',
    folder_path + 'nbai_curitiba_20240728.tif',
    folder_path + 'ndvi_curitiba_20240728.tif',
    folder_path + 'ndwi_curitiba_20240728.tif'
]

# Verificar se todos os arquivos existem
for path in file_paths:
    if not os.path.exists(path):
        raise FileNotFoundError(f"O arquivo {path} não foi encontrado. Certifique-se de que o script está no mesmo diretório dos arquivos .tif.")

print("Carregando imagens .tif...")

# Lista para armazenar os arrays das imagens
image_arrays = []
profile = None
height, width = 0, 0
nodata_value = None

# Pega as informações geoespaciais do primeiro arquivo para usar depois
with rasterio.open(file_paths[0]) as src:
    profile = src.profile
    height, width = src.height, src.width
    nodata_value = src.nodata

for path in file_paths:
    with rasterio.open(path) as src:
        # Garante que todas as imagens têm a mesma dimensão
        if src.height != height or src.width != width:
            raise ValueError(f"A imagem {path} tem dimensões ({src.height}, {src.width}) diferentes da primeira imagem ({height}, {width}).")
        image_arrays.append(src.read(1))

# Empilha as imagens para criar um array com múltiplos canais (altura, largura, canais)
stacked_images = np.stack(image_arrays, axis=-1)
print(f"Dimensão dos dados empilhados: {stacked_images.shape}")

# --- 2. PRÉ-PROCESSAMENTO DOS DADOS ---

# Remodelar para uma lista de pixels (n_pixels, n_canais)
num_pixels = height * width
pixel_vectors = stacked_images.reshape((num_pixels, stacked_images.shape[2]))

# Identificar e remover pixels com valor 'NoData' para o treinamento
# Assumimos que se um canal tem NoData, o pixel todo é inválido
# lidando com np.nan e valores nodata
valid_pixels_mask = ~np.isnan(pixel_vectors).any(axis=1)
if nodata_value is not None:
    valid_pixels_mask &= ~np.any(pixel_vectors == nodata_value, axis=1)

training_data = pixel_vectors[valid_pixels_mask]

print(f"Total de pixels: {num_pixels}")
print(f"Pixels válidos para treinamento: {training_data.shape[0]}")

# Normalizar os dados para que tenham média 0 e variância 1
scaler = StandardScaler()

print("\nNormalizando os dados com StandardScaler (média 0, variância 1)...")
training_data_normalized = scaler.fit_transform(training_data)

# --- 3. CONSTRUÇÃO DO MODELO AUTOENCODER ---

# Parâmetros do modelo
input_dim = training_data_normalized.shape[1]  # 5 canais
latent_dim = 3  # Dimensão do espaço latente (bottleneck)

# Camada de entrada
input_layer = Input(shape=(input_dim,), name='Input_Layer')

# Encoder
encoder = Dense(16, activation='relu', name='Encoder_Layer_1')(input_layer)
encoder = Dense(8, activation='relu', name='Encoder_Layer_2')(encoder)
encoder_output = Dense(latent_dim, activation='relu', name='Bottleneck')(encoder)

# Modelo do Encoder
encoder_model = Model(inputs=input_layer, outputs=encoder_output, name='Encoder')

# Decoder
decoder = Dense(8, activation='relu', name='Decoder_Layer_1')(encoder_output)
decoder = Dense(16, activation='relu', name='Decoder_Layer_2')(decoder)
decoder_output = Dense(input_dim, activation='sigmoid', name='Output_Layer')(decoder)

# Modelo completo do Autoencoder
autoencoder_model = Model(inputs=input_layer, outputs=decoder_output, name='Autoencoder')

# Compilar o modelo
autoencoder_model.compile(optimizer='adam', loss='mean_squared_error')
autoencoder_model.summary()

# --- 4. TREINAMENTO DO MODELO ---

print("\nIniciando o treinamento do autoencoder...")
autoencoder_model.fit(
    training_data_normalized,
    training_data_normalized,
    epochs=25,
    batch_size=256,
    shuffle=True,
    verbose=1
)
print("Treinamento concluído.")

# --- 5. CLUSTERIZAÇÃO COM K-MEANS ---

print("\nGerando representações latentes com o encoder...")
# IMPORTANTE: Use o mesmo scaler para transformar todos os dados antes de prever
all_pixels_normalized = scaler.transform(pixel_vectors[valid_pixels_mask])
latent_representation = encoder_model.predict(training_data_normalized)

print("Aplicando K-Means para agrupar os pixels...")
n_clusters = 2
kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
cluster_labels = kmeans.fit_predict(latent_representation)

# --- 6. GERAÇÃO E VISUALIZAÇÃO DA IMAGEM DE SAÍDA ---

print("Gerando a imagem de saída classificada...")

# Criar um array para a imagem final, com um valor para 'NoData'
# Usamos -1 como nosso valor nodata para os clusters
output_image_data = np.full(num_pixels, -1, dtype=np.int32)

# Preencher o array com os rótulos dos clusters para os pixels válidos
output_image_data[valid_pixels_mask] = cluster_labels

# Remodelar o array para as dimensões originais da imagem
classified_image = output_image_data.reshape((height, width))

# Salvar a imagem classificada como um novo arquivo .tif
output_filename_tif = 'imagem_clusterizada_k_2.tif'
if profile:
    profile.update(dtype=rasterio.int32, count=1, nodata=-1)
    with rasterio.open(output_filename_tif, 'w', **profile) as dst:
        dst.write(classified_image.astype(rasterio.int32), 1)
    print(f"\nImagem classificada salva como: {output_filename_tif}")

# Visualizar a imagem de saída
plt.figure(figsize=(10, 10))
masked_array = np.ma.masked_where(classified_image == -1, classified_image)
plt.imshow(masked_array, cmap='viridis', interpolation='nearest')
plt.title(f'Pixels Agrupados em {n_clusters} Categorias')
cbar = plt.colorbar(label='ID do Cluster', ticks=range(n_clusters))
output_filename_png = 'visualizacao_clusterizada.png'
plt.savefig(output_filename_png)
plt.show()

print(f"Visualização da imagem salva como: {output_filename_png}")

# Elbow Method

# Lista para armazenar os valores de inércia (WCSS)
wcss = []
# Intervalo de valores de k que vamos testar
k_range = range(1, 11) 

print("Calculando a inércia para diferentes valores de k...")
for i in k_range:
    # Cria e treina o modelo K-Means
    kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42, n_init=10)
    kmeans.fit(latent_representation)
    
    # Adiciona o valor da inércia (WCSS) à lista
    wcss.append(kmeans.inertia_)

# Plotar o gráfico do cotovelo
plt.figure(figsize=(10, 6))
plt.plot(k_range, wcss, marker='o', linestyle='--')
plt.title('Método do Cotovelo (Elbow Method)')
plt.xlabel('Número de Clusters (k)')
plt.ylabel('Inércia (WCSS)')
plt.xticks(k_range)
plt.grid(True)
plt.show()