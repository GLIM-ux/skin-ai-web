import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import streamlit as st
from transformers import pipeline
from PIL import Image

# Настройка страницы
st.set_page_config(page_title="ИИ-Диагностика кожи", page_icon="🩺", layout="centered")

# 👇 Наше предупреждение о безопасности 👇
st.warning("""
**⚠️ Внимание! Ограничения программы:**
Нейросеть обучена только на 7 видах **новообразований** (родинки, меланома, кератоз и др.). 
Она **НЕ РАСПОЗНАЕТ**:
* Здоровую кожу без новообразований (может ошибочно принять за родинку)
* Синяки, гематомы и травмы
* Прыщи, экзему, лишай и другие воспаления

Пожалуйста, используйте сервис только для анализа подозрительных родинок и пятен.
""")

st.title("🩺 Анализ новообразований кожи")
st.write("Загрузите фото родинки или пятна, и нейросеть проанализирует его.")

# Функция загрузки модели (ленивая загрузка, чтобы сайт открывался быстрее)
@st.cache_resource
def load_model():
    return pipeline("image-classification", model="Anwarkh1/Skin_Cancer-Image_Classification")

def translate_label(raw_label):
    text = str(raw_label).lower()
    if "melanoma" in text or text == "mel": return "Меланома (РАК)"
    if "actinic" in text or text == "akiec": return "Актинический кератоз (предрак)"
    if "benign" in text or "keratosis-like" in text or text == "bkl": return "Доброкачественный кератоз"
    if "basal" in text or text == "bcc": return "Базальноклеточный рак"
    if "nevi" in text or "nevus" in text or text == "nv": return "Невус (обычная родинка)"
    if "vascular" in text or text == "vasc": return "Сосудистое поражение"
    if "dermatofibroma" in text or text == "df": return "Дерматофиброма"
    return raw_label

# Кнопка загрузки фото
uploaded_file = st.file_uploader("Выберите фото для анализа...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Ваше фото", use_container_width=True)
    
    with st.spinner("Нейросеть загружается и анализирует... Пожалуйста, подождите."):
        if 'classifier' not in st.session_state:
            st.session_state.classifier = load_model()
            
        classifier = st.session_state.classifier
        results = classifier(image, top_k=3)
        
    st.subheader("Результаты анализа:")
    
    for i, res in enumerate(results):
        raw_label = res['label']
        confidence = res['score']
        russian_name = translate_label(raw_label)
        
        st.write(f"**{i+1}. {russian_name}** ({confidence:.1%})")
        st.progress(float(confidence))
    
    top_conf = results[0]['score']
    
    # Предупреждение, если уверенность низкая
    if top_conf < 0.60:
        st.warning("⚠️ ВНИМАНИЕ: Модель не уверена в диагнозе. Пожалуйста, обратитесь к врачу!")
    else:
        st.success("✅ Анализ завершен.")
        
    st.info("Помните: Искусственный интеллект не заменяет профессионального врача!")
