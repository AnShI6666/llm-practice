"""Streamlit 界面：只通过 HTTP 调用 FastAPI，不 import core。"""
import os

import httpx
import streamlit as st

API = os.getenv("API_BASE", "http://127.0.0.1:8000")

st.title("本地文档问答")
q = st.text_input("问一个问题")

if st.button("提问") and q:
    with st.spinner("检索并生成中..."):
        r = httpx.post(
            f"{API}/ask",
            json={"question": q},
            timeout=60,
        )

    if r.status_code != 200:
        st.error(f"服务返回 {r.status_code}")
    else:
        data = r.json()
        st.write(data["answer"])

        if data["abstained"]:
            st.info("资料不足，已拒答")

        for c in data["citations"]:
            with st.expander(f"[{c['marker']}] {c['doc_id']}"):
                st.code(c["quote"])