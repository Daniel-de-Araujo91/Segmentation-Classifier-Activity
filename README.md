# 🐾 Segmentação Semântica de Pets no Android


## 📋 Sobre o Projeto

Este projeto foi desenvolvido como atividade prática da disciplina **Deep Learning 2026 - UFAL**.

O objetivo é treinar um modelo de segmentação semântica capaz de identificar e separar visualmente um pet do fundo da imagem, e executar esse modelo em tempo real em um smartphone Android, sem necessidade de internet.

---

## 🧠 Como Funciona

### Pipeline completo

```
Foto do celular
      ↓
Pré-processamento
(resize 128×128, normalização ImageNet)
      ↓
Modelo UNet (.tflite rodando no celular)
      ↓
Máscara de segmentação (3 classes)
      ↓
Overlay na imagem original
      ↓
Resultado na tela
```

### Classes identificadas

| Cor | Classe | Descrição |
|-----|--------|-----------|
| 🔴 Vermelho | Pet | Região do animal (gato, cachorro, coelho) |
| 🔵 Azul | Fundo | Área ao redor do animal |
| 🟡 Amarelo | Contorno | Borda de transição entre pet e fundo |

### Arquitetura do modelo

- **Modelo:** UNet com 4 níveis de downsampling
- **Dataset:** Oxford-IIIT Pet (37 raças de gatos e cachorros)
- **Input:** imagem RGB 128×128 normalizada com média e desvio padrão ImageNet
- **Output:** mapa de probabilidades 128×128×3 (uma camada por classe)
- **Formato:** TensorFlow Lite FP32
- **Inferência:** local no dispositivo, sem internet

---

## 📱 Funcionalidades do App

- 📷 Captura de imagem pela **câmera** do celular
- 🖼️ Seleção de imagem da **galeria**
- ▶️ Botão dedicado para **executar a segmentação**
- 📊 Exibe após a inferência:
  - Tempo de processamento (ms)
  - Porcentagem de pixels por classe
  - Diagnóstico automático da detecção
- 🔴🔵🟡 Máscara colorida **sobreposta** à imagem original
- ✅ Funciona **100% offline**

---

## 🗂️ Estrutura do Repositório

```
📦 repositorio/
├── 📁 colab_notebook/
│   └── semantic_segmentation.ipynb    # Script de treinamento completo
├── 📁 android_app/
│   └── SemanticSegmentation/        # Projeto Android (IntelliJ/Android Studio)
│       ├── app/src/main/
│       │   ├── assets/
│       │   │   └── model.tflite     # Modelo exportado
│       │   ├── java/com/example/segmentation/
│       │   │   ├── MainActivity.kt           # Tela principal
│       │   │   └── SegmentationClassifier.kt # Lógica de inferência TFLite
│       │   └── res/layout/
│       │       └── activity_main.xml         # Layout da tela
│       └── app/build.gradle.kts     # Dependências do projeto
├── 📁 android_apk/
│   └── app-release.apk
├── 📁 resultados/
│   ├── predictions.png              # Exemplos de segmentação (Python)
│   ├── training_history.png         # Gráfico de loss e métricas
│   └── screenshot_app.png           # Print do app funcionando
└── README.md
```

---

## ⚙️ Como Rodar

### Pré-requisitos

- Python 3.10 (para treinamento)
- Google Colab (recomendado) ou ambiente local com CUDA 11.8
- IntelliJ IDEA com plugin Android instalado
- Android SDK API 36
- Smartphone Android (API 24+, Android 7.0 ou superior)

---

### Parte 1 — Treinamento (Google Colab)

**1. Abrir o Colab e ativar GPU**
```
Ambiente de execução → Alterar tipo → GPU T4
```

**2. Instalar dependências**
```python
!pip install torchmetrics onnx onnxruntime tensorflow tf2onnx -q
```

**3. Executar o script**
```python
exec(open('semantic_segmentation.py').read())
```

**4. Exportar o modelo**
```python
export_to_tflite("best_unet.pth", "model.tflite")
```

**5. Baixar o arquivo** `model.tflite` gerado

---

### Parte 2 — App Android (IntelliJ IDEA)

**1. Abrir o projeto**
```
File → Open → selecionar pasta android_app/SemanticSegmentation
```

**2. Colocar o modelo**
```
Copiar model.tflite para:
app/src/main/assets/model.tflite
```

**3. Sincronizar o Gradle**
```
Clicar em "Sync Now" no banner amarelo
```

**4. Compilar e instalar**

Via terminal do IntelliJ:
```powershell
# Debug (para testes)
.\gradlew.bat assembleDebug

# Release (para distribuir)
.\gradlew.bat assembleRelease
```

APK gerado em:
```
app/build/outputs/apk/debug/app-debug.apk
app/build/outputs/apk/release/app-release.apk
```

**5. Instalar no celular**

Conecte via USB com Depuração USB ativada e clique em **Run ▶** no IntelliJ,
ou copie o APK para o celular e abra o arquivo (ativar "Instalar de fontes desconhecidas").

---

## 📊 Resultados do Treinamento

| Métrica | Valor |
|---------|-------|
| mIoU final | 0.7702 |
| Acurácia | 0.9039 |
| Épocas | 40 |
| Dataset | Oxford-IIIT Pet (subset 3600) |
| Tempo de treino | ~15 min (Colab T4) |
| Tempo de inferência (celular) | ~100-500 ms |


---

## 🔧 Dependências principais

### Python / Treinamento
| Biblioteca | Versão | Uso |
|------------|--------|-----|
| PyTorch | 2.x | Framework de deep learning |
| torchvision | 2.x | Dataset Oxford-IIIT Pet |
| torchmetrics | latest | Cálculo de mIoU e Acurácia |
| TensorFlow | 2.x | Exportação para TFLite |
| tf2onnx | latest | Conversão PyTorch → ONNX → TFLite |

### Android
| Biblioteca | Versão | Uso |
|------------|--------|-----|
| TensorFlow Lite | 2.17.0 | Execução do modelo no celular |
| AndroidX AppCompat | 1.6.1 | Compatibilidade de UI |
| Material Components | 1.12.0 | Botões e componentes visuais |

---

## 📝 Entregáveis (Classroom)

- [x] Print do app funcionando com segmentação (`resultados/screenshot_app.png`)
- [x] Link do repositório GitHub

---

## 👨‍💻 Autor

**Daniel**
Disciplina: Deep Learning 2026
CC — Instituto de Computação — UFAL