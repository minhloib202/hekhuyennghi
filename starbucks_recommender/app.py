import io
import pandas as pd
import plotly.express as px
import streamlit as st
from preprocessing import load_drinks
from recommender import recommend, MOOD_PROFILES
from evaluation import evaluate_feedback

st.set_page_config(page_title='Starbucks Drink Recommender', page_icon='☕', layout='wide')
st.markdown('''<style>.block-container{padding-top:1.6rem}h1,h2,h3{color:#17633e}
[data-testid="stMetric"]{background:#f3f8f4;padding:12px;border-radius:10px}</style>''', unsafe_allow_html=True)

@st.cache_data
def read_data(file_bytes):
    return load_drinks(io.BytesIO(file_bytes))

st.sidebar.title('☕ Starbucks Recommender')
st.sidebar.caption('Đồ án Công nghệ Khoa học Dữ liệu')
source = st.sidebar.file_uploader('Tải Starbucks Dataset (.csv)', type='csv')
if source is None:
    from pathlib import Path
    default_path = Path(__file__).parent / 'data' / 'starbucks.csv'
    if default_path.exists():
        file_bytes = default_path.read_bytes()
        st.sidebar.success('Đã tải data/starbucks.csv')
    else:
        st.info('Vui lòng tải Starbucks Nutrition CSV ở thanh bên, hoặc đặt file tại data/starbucks.csv. Dự án không tự tạo dữ liệu giả.')
        st.stop()
else:
    file_bytes = source.getvalue()
try:
    df = read_data(file_bytes)
except Exception as exc:
    st.error(f'Không thể đọc dữ liệu: {exc}')
    st.stop()
if df.empty:
    st.warning('CSV không có dòng đồ uống hợp lệ.')
    st.stop()

if 'liked' not in st.session_state:
    st.session_state.liked = []
if 'feedback' not in st.session_state:
    st.session_state.feedback = []
if 'history' not in st.session_state:
    st.session_state.history = []

page = st.sidebar.radio('Điều hướng', ['🏠 Tổng quan', '🎯 Khuyến nghị', '📊 Phân tích dữ liệu', '🧪 Đánh giá & phản hồi'])

def metric_fmt(v, unit):
    return 'Không rõ' if pd.isna(v) else f'{v:g} {unit}'

if page == '🏠 Tổng quan':
    st.title('☕ Hệ thống khuyến nghị đồ uống Starbucks')
    st.write('Cá nhân hóa gợi ý dựa trên tâm trạng, sở thích dinh dưỡng và các đồ uống đã thích.')
    a,b,c = st.columns(3)
    a.metric('Số lựa chọn đồ uống', len(df))
    b.metric('Danh mục', df['category'].nunique())
    c.metric('Đồ uống đã thích', len(st.session_state.liked))
    st.subheader('Dữ liệu đã chuẩn hóa')
    st.dataframe(df.head(30), use_container_width=True, hide_index=True)
    st.caption('Các giá trị dinh dưỡng thiếu được giữ là NaN. Một đồ uống có thể có nhiều kích cỡ.')
    st.info('Tâm trạng được ánh xạ bằng quy tắc thiết kế, không phải nhãn gốc của Starbucks Dataset và không phải tuyên bố về tác dụng sức khỏe.')

elif page == '🎯 Khuyến nghị':
    st.title('🎯 Khuyến nghị đồ uống cá nhân hóa')
    left, right = st.columns(2)
    with left:
        mood = st.selectbox('Tâm trạng', list(MOOD_PROFILES))
        sweetness = st.select_slider('Độ ngọt', ['Ít ngọt','Vừa','Ngọt'], value='Vừa')
        caffeine = st.selectbox('Caffeine', ['Không quan trọng','Không caffeine','Ít caffeine','Nhiều caffeine'])
    with right:
        category = st.selectbox('Danh mục', ['Tất cả'] + sorted(df['category'].unique().tolist()))
        limit = st.checkbox('Giới hạn calories')
        max_cal = st.number_input('Calories tối đa', min_value=0, max_value=1500, value=250, step=25, disabled=not limit)
        top_k = st.slider('Số gợi ý', 1, 10, 5)
    if st.button('✨ Gợi ý đồ uống', type='primary'):
        result = recommend(df, mood, sweetness, caffeine, max_cal if limit else None, category,
                           st.session_state.liked, top_k)
        st.session_state.history.append({'mood':mood, 'sweetness':sweetness, 'caffeine':caffeine, 'count':len(result)})
        st.session_state.latest = result
    if 'latest' in st.session_state:
        result = st.session_state.latest
        if result.empty:
            st.warning('Không có đồ uống đáp ứng bộ lọc. Hãy nới giới hạn hoặc đổi danh mục.')
        else:
            st.subheader('Top đồ uống phù hợp')
            for i, (_, drink) in enumerate(result.iterrows(), start=1):
                with st.container(border=True):
                    x,y = st.columns([4,1])
                    x.markdown(f'**{i}. {drink["display_name"]}**')
                    x.caption(f'{drink["category"]} | Calories: {metric_fmt(drink["calories"], "kcal")} | Đường: {metric_fmt(drink["sugar_g"], "g")} | Caffeine: {metric_fmt(drink["caffeine_mg"], "mg")}')
                    x.write(drink['reason'])
                    y.metric('Điểm phù hợp', f'{drink["score"]:.1f}/100')
                    if pd.notna(drink['cosine_similarity']):
                        y.caption(f'Cosine: {drink["cosine_similarity"]:.3f}')
                    if x.button('❤️ Thích đồ uống này', key=f'like_{drink["drink_id"]}'):
                        if drink['drink_id'] not in st.session_state.liked:
                            st.session_state.liked.append(drink['drink_id'])
                        st.success('Đã lưu sở thích. Nhấn Gợi ý để cập nhật kết quả.')
            st.caption('Điểm là độ phù hợp theo quy tắc và cosine, không phải xác suất dự đoán.')

elif page == '📊 Phân tích dữ liệu':
    st.title('📊 Phân tích Starbucks Dataset')
    st.plotly_chart(px.histogram(df, x='category', title='Số lựa chọn theo danh mục'), use_container_width=True)
    numeric = st.selectbox('Chỉ số dinh dưỡng', ['calories','sugar_g','caffeine_mg','fat_g','protein_g','carbs_g'])
    valid = df.dropna(subset=[numeric])
    if not valid.empty:
        st.plotly_chart(px.box(valid, x='category', y=numeric, title=f'Phân bố {numeric} theo danh mục'), use_container_width=True)
    corr = df[['calories','sugar_g','caffeine_mg','fat_g','protein_g','carbs_g']].corr()
    st.plotly_chart(px.imshow(corr, text_auto='.2f', zmin=-1, zmax=1, color_continuous_scale='RdBu_r', title='Tương quan Pearson'), use_container_width=True)
    st.subheader('Tỷ lệ thiếu dữ liệu')
    st.dataframe((df.isna().mean()*100).round(1).rename('Thiếu (%)').to_frame(), use_container_width=True)

else:
    st.title('🧪 Đánh giá và phản hồi')
    st.write('Precision@K, Recall@K và NDCG@K chỉ được tính từ nhãn thích/không thích do người dùng cung cấp.')
    st.caption('Định dạng CSV: session_id,drink_id,rank,liked. Mỗi session là một danh sách gợi ý; liked = 1 nếu thích, 0 nếu không.')
    uploaded = st.file_uploader('Tải dữ liệu phản hồi thật', type='csv', key='eval_csv')
    k = st.slider('K', 1, 10, 5, key='eval_k')
    if uploaded is not None:
        try:
            metrics = evaluate_feedback(df, pd.read_csv(uploaded), k)
            if metrics is None:
                st.warning('Không có phiên phản hồi hợp lệ với ít nhất một đồ uống được thích.')
            else:
                values, n = metrics
                st.caption(f'Đánh giá trên {n} phiên có phản hồi tích cực; kết quả trên tập đã hiển thị, không phải kiểm định ngoài mẫu.')
                cols = st.columns(3)
                for col, (key, val) in zip(cols, values.items()):
                    col.metric(key, f'{val:.3f}' if pd.notna(val) else 'N/A')
        except Exception as exc:
            st.error(f'Không thể đánh giá: {exc}')
    st.subheader('Danh sách yêu thích hiện tại')
    favorites = df[df['drink_id'].isin(st.session_state.liked)]
    st.dataframe(favorites[['drink_id','display_name','category']], use_container_width=True, hide_index=True)
    if st.button('Xóa danh sách yêu thích'):
        st.session_state.liked = []
        st.rerun()
    st.caption('Danh sách yêu thích được lưu trong phiên Streamlit hiện tại; chưa có cơ sở dữ liệu tài khoản.')
    st.subheader('Lịch sử thao tác trong phiên')
    st.dataframe(pd.DataFrame(st.session_state.history), use_container_width=True, hide_index=True)
