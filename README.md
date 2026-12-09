# 肌少症患者抑郁风险预测网页（Streamlit）

## 文件清单

| 文件 | 作用 |
|---|---|
| `app.py` | 网页主程序 |
| `ann_model.pkl` | 训练好的 ANN 模型（8 个变量） |
| `requirements.txt` | 依赖包版本 |

## 本地运行

```bash
pip install -r requirements.txt
streamlit run app.py
```

浏览器会自动打开 `http://localhost:8501`。

## 部署到公网（免费）

1. 在 GitHub 新建一个仓库（例如 `sarcopenia-depression-app`），把上面三个文件上传。
2. 打开 https://share.streamlit.io ，用 GitHub 账号登录。
3. 点击 **New app**，选择该仓库、分支 `main`、主文件 `app.py`。
4. 点击 **Deploy**，等待 2–5 分钟。
5. 得到形如 `https://xxx.streamlit.app` 的公开链接。

## 论文里的写法

> The final model was deployed as an interactive web application using the
> Streamlit framework in Python, which allows clinicians to enter the eight
> predictors and obtain an individualised probability of depressive symptoms.
> The application was made publicly accessible through Streamlit Community
> Cloud (URL).

## 注意事项

- `scikit-learn` 版本必须与训练时一致（1.9.1），否则 `pickle` 可能加载失败。
- 免费实例长时间无人访问会休眠，首次打开需等待约 30 秒。
- 不要在应用里存储任何患者信息；页面需注明仅用于科研。
