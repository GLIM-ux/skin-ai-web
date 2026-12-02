import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import streamlit as st
from transformers import pipeline
from PIL import Image

st.set_page_config(page_title="ИИ-Диагностика кожи", page_icon="🩺", layout="centered")

st.warning("""
**⚠️ Внимание! Ограничения программы:**
Нейросеть обучена только на 7 видах новообразований. Она НЕ РАСПОЗНАЕТ здоровую кожу, синяки, травмы и прыщи.
""")

st.title("🩺 Анализ новообразований кожи")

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

# --- БЛОК АНАЛИЗА ФОТО ---
uploaded_file = st.file_uploader("Выберите фото для анализа...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Ваше фото", use_container_width=True)
    
    with st.spinner("Нейросеть анализирует..."):
        if 'classifier' not in st.session_state:
            st.session_state.classifier = load_model()
            
        classifier = st.session_state.classifier
        results = classifier(image, top_k=3)
        
    st.subheader("Результаты анализа:")
    for i, res in enumerate(results):
        russian_name = translate_label(res['label'])
        st.write(f"**{i+1}. {russian_name}** ({res['score']:.1%})")
        st.progress(float(res['score']))
        
    # Запоминаем главный диагноз для чата
    st.session_state.top_diagnosis = translate_label(results[0]['label'])
    st.session_state.top_conf = results[0]['score']

# --- БЛОК ЧАТА (ДИАЛОГА) ---
st.divider()
st.subheader("💬 Задайте вопрос ИИ-консультанту")

# Инициализируем историю чата, если ее нет
if "messages" not in st.session_state:
    st.session_state.messages = []

# Показываем прошлые сообщения
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Если пользователь написал что-то в чат
if prompt := st.chat_input("Например: Что делать дальше?"):
    # Добавляем сообщение пользователя
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Логика ответа бота
    with st.chat_message("assistant"):
        response = ""
        prompt_lower = prompt.lower()
        
        # Если фото еще не загружено
        if "top_diagnosis" not in st.session_state:
            response = "Пожалуйста, сначала загрузите фотографию родинки или пятна, чтобы я мог провести анализ."
        else:
            diag = st.session_state.top_diagnosis
            # Отвечаем в зависимости от вопроса и диагноза
            if "что делать" in prompt_lower or "дальше" in prompt_lower:
                if "РАК" in diag or "предрак" in diag:
                    response = f"Учитывая результат анализа ({diag}), вам необходимо **срочно обратиться к врачу-дерматологу или онкологу**. Не откладывайте визит. Врач проведет дерматоскопию и поставит точный диагноз."
                else:
                    response = f"Результат анализа ({diag}) чаще всего является доброкачественным. Однако, если новообразование меняет цвет, форму или начинает кровоточить — обязательно покажитесь врачу."
            elif "симптом" in prompt_lower:
                if "РАК" in diag:
                    response = "Симптомы злокачественных образований: асимметрия, неровные края, неоднородный цвет, диаметр более 6 мм, изменение во времени. Если вы заметили это у себя — обратитесь к врачу!"
                else:
                    response = "Доброкачественные родинки обычно симметричны, имеют ровные края и однородный цвет. Но следить за ними все равно нужно."
            elif "опасно" in prompt_lower or "это плохо" in prompt_lower:
                if "РАК" in diag or "предрак" in diag:
                    response = "Да, это потенциально опасно. Нейросеть — это не врач, но она указывает на высокий риск. Пожалуйста, не паникуйте, но как можно скорее проконсультируйтесь со специалистом."
                else:
                    response = "По оценке нейросети, это не похоже на злокачественную опухоль. Но для собственного спокойствия лучше показаться дерматологу."
            else:
                response = "Я — узкоспециализированный ИИ. Я умею анализировать родинки и отвечать на базовые вопросы о них (например: 'что делать', 'какие симптомы', 'это опасно'). Для более сложных вопросов обратитесь к врачу."
                
        st.markdown(response)
        # Сохраняем ответ бота в историю
        st.session_state.messages.append({"role": "assistant", "content": response})
