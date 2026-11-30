@echo off
rem Abre a aplicação no navegador (http://localhost:8501). Para fechar, feche esta janela.
cd /d "%~dp0..\..\.."
start "" http://localhost:8501
python -m streamlit run project3/src/aplicacao/app.py --server.address localhost --server.port 8501 --server.headless true --browser.gatherUsageStats false
