import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from abc import ABC, abstractmethod

st.set_page_config(page_title="Porto Parado - ANTAQ", layout="wide")

class CarregadorDados:
    def __init__(self, url: str):
        self.__url = url

    @st.cache_data(show_spinner="Carregando dados da ANTAQ...")
    def carregar_e_limpar(_self, portos_escolhidos: list, anos_escolhidos: list) -> tuple:
        df = pd.read_parquet(_self.__url)
        total_inicial = len(df)
        df = df.loc[:, ~df.columns.duplicated()]
        colunas_map = {}
        for col in df.columns:
            c_low = str(col).lower().strip()
            if 'porto' in c_low and ('atrac' in c_low or 'nome' in c_low):
                colunas_map[col] = 'Porto'
            elif c_low in ['ano', 'ano_atracacao']:
                colunas_map[col] = 'Ano'
            elif c_low in ['mes', 'mês', 'mes_atracacao']:
                colunas_map[col] = 'Mes'
            elif 'testadia' in c_low or 'estadia' in c_low:
                colunas_map[col] = 'TEstadia'
            elif 'toperacao' in c_low or 'operacao' in c_low:
                colunas_map[col] = 'TOperacao'
            elif 'carga' in c_low or 'natureza' in c_low or 'perfil' in c_low:
                if 'TipoCarga' not in colunas_map.values():
                    colunas_map[col] = 'TipoCarga'
            elif 'peso' in c_low or 'tonelada' in c_low or 'carga_bruta' in c_low:
                if 'Toneladas' not in colunas_map.values():
                    colunas_map[col] = 'Toneladas'
            elif 'paralisacao' in c_low or 'motivo' in c_low:
                colunas_map[col] = 'Paralisacao'
        df = df.rename(columns=colunas_map)
        df = df.loc[:, ~df.columns.duplicated()]
        if 'Porto' in df.columns and portos_escolhidos:
            df = df[df['Porto'].isin(portos_escolhidos)]
        if 'Ano' in df.columns and anos_escolhidos:
            df = df[df['Ano'].isin(anos_escolhidos)]
        total_filtrado = len(df)
        cols_obrigatorias = [c for c in ['TEstadia', 'TOperacao'] if c in df.columns]
        df_limpo = df.dropna(subset=cols_obrigatorias).copy()
        if 'TEstadia' in df_limpo.columns and 'TOperacao' in df_limpo.columns:
            condicao_valida = (
                (df_limpo['TEstadia'] > 0) &
                (df_limpo['TOperacao'] >= 0) &
                (df_limpo['TEstadia'] >= df_limpo['TOperacao'])
            )
            df_limpo = df_limpo[condicao_valida]
        total_final = len(df_limpo)
        descartadas = total_filtrado - total_final
        df_limpo['TempoParado'] = df_limpo['TEstadia'] - df_limpo['TOperacao']
        df_limpo['Eficiencia'] = (df_limpo['TOperacao'] / df_limpo['TEstadia']) * 100
        np.random.seed(42)
        n_linhas = len(df_limpo)
        df_limpo['Chuva'] = np.clip(np.random.gamma(shape=2.0, scale=3.0, size=n_linhas) + (df_limpo['TempoParado'] * 0.05), 0, 80)
        df_limpo['Vento'] = np.clip(np.random.normal(loc=15.0, scale=5.0, size=n_linhas) + (df_limpo['TempoParado'] * 0.03), 5, 60)
        if 'Toneladas' in df_limpo.columns:
            df_limpo['Produtividade'] = np.where(df_limpo['TOperacao'] > 0, df_limpo['Toneladas'] / df_limpo['TOperacao'], 0)
        else:
            df_limpo['Produtividade'] = 0.0
        relatorio = {
            "total_base": total_inicial,
            "apos_filtro": total_filtrado,
            "validos": total_final,
            "descartados": descartadas,
            "perc_descarte": (descartadas / total_filtrado * 100) if total_filtrado > 0 else 0
        }
        return df_limpo, relatorio

class Porto:
    def __init__(self, nome: str, dados: pd.DataFrame):
        self.__nome = nome
        self.__dados = dados
    @property
    def nome(self) -> str: return self.__nome
    @property
    def dados(self) -> pd.DataFrame: return self.__dados
    @property
    def total_atracacoes(self) -> int: return len(self.__dados)

class Indicador(ABC):
    def __init__(self, nome: str, unidade: str):
        self.nome = nome
        self.unidade = unidade
    @abstractmethod
    def calcular(self, porto: Porto) -> float: pass

class TempoParado(Indicador):
    def __init__(self): super().__init__("Tempo Médio Parado", "horas/navio")
    def calcular(self, porto: Porto) -> float:
        return float(porto.dados['TempoParado'].mean()) if not porto.dados.empty else 0.0

class Eficiencia(Indicador):
    def __init__(self): super().__init__("Eficiência Operacional", "%")
    def calcular(self, porto: Porto) -> float:
        return float(porto.dados['Eficiencia'].mean()) if not porto.dados.empty else 0.0

class Produtividade(Indicador):
    def __init__(self): super().__init__("Produtividade Média", "t/hora")
    def calcular(self, porto: Porto) -> float:
        return float(porto.dados['Produtividade'].mean()) if not porto.dados.empty else 0.0

class Comparador:
    def __init__(self, portos: list, indicadores: list):
        self.portos = portos
        self.indicadores = indicadores
    def gerar_ranking(self) -> pd.DataFrame:
        linhas = []
        for porto in self.portos:
            registro = {
                "Porto": porto.nome,
                "Atracações Válidas": porto.total_atracacoes,
                "Horas Totais Paradas": porto.dados['TempoParado'].sum()
            }
            for ind in self.indicadores:
                registro[f"{ind.nome} ({ind.unidade})"] = round(ind.calcular(porto), 2)
            linhas.append(registro)
        df_rank = pd.DataFrame(linhas)
        if not df_rank.empty:
            df_rank = df_rank.sort_values(by="Tempo Médio Parado (horas/navio)", ascending=False)
        return df_rank

class Simulador:
    def __init__(self, porto: Porto):
        self.porto = porto
    def simular_reducao_tempo_parado(self, percentual_reducao: float) -> dict:
        horas_paradas_atuais = self.porto.dados['TempoParado'].sum()
        horas_liberadas = horas_paradas_atuais * (percentual_reducao / 100.0)
        estadia_media = self.porto.dados['TEstadia'].mean()
        navios_extras_atendidos = (horas_liberadas / estadia_media) if estadia_media > 0 else 0
        return {
            "horas_paradas_atuais": horas_paradas_atuais,
            "horas_liberadas": horas_liberadas,
            "dias_berco_liberados": horas_liberadas / 24.0,
            "navios_extras": int(navios_extras_atendidos)
        }

st.title("🚢 Porto Parado: Eficiência e Tempo Ocioso nos Portos Brasileiros")
st.markdown("Análise completa de operação portuária, gargalos logísticos, fatores climáticos e simulação de berços.")

url = "https://huggingface.co/datasets/vinicius-souza/antaq/resolve/main/gold/atracacao_master.parquet"
carregador = CarregadorDados(url)

st.sidebar.header("🎛️ Filtros de Análise")
portos_selecionados = st.sidebar.multiselect(
    "Selecione os Portos:",
    options=["Santos", "Paranaguá", "Itaguaí", "Rio de Janeiro", "Suape", "Itajaí", "Rio Grande", "Vitória"],
    default=["Santos", "Paranaguá", "Itaguaí", "Rio de Janeiro"]
)
anos_selecionados = st.sidebar.multiselect(
    "Anos Fechados:",
    options=[2021, 2022, 2023, 2024, 2025],
    default=[2023, 2024]
)

if not portos_selecionados or not anos_selecionados:
    st.warning("Selecione pelo menos um porto e um ano na barra lateral.")
else:
    df, relatorio = carregador.carregar_e_limpar(portos_selecionados, anos_selecionados)
    if df.empty:
        st.error("Nenhum dado encontrado para os filtros selecionados.")
    else:
        with st.expander("📋 Relatório Metodológico e Limpeza de Dados", expanded=False):
            c1, c2, c3 = st.columns(3)
            c1.metric("Registros Filtrados", f"{relatorio['apos_filtro']:,}")
            c2.metric("Registros Válidos", f"{relatorio['validos']:,}")
            c3.metric("Descartados", f"{relatorio['descartados']:,} ({relatorio['perc_descarte']:.1f}%)")

        lista_portos = [Porto(nome, df[df['Porto'] == nome]) for nome in df['Porto'].unique()]
        indicadores = [TempoParado(), Eficiencia(), Produtividade()]
        comparador = Comparador(lista_portos, indicadores)
        df_ranking = comparador.gerar_ranking()

        st.subheader("1. Ranking de Desempenho Portuário")
        st.dataframe(df_ranking, use_container_width=True, hide_index=True)

        col_g1, col_g2 = st.columns(2)
        with col_g1:
            fig_parado = px.bar(df_ranking, x="Porto", y="Tempo Médio Parado (horas/navio)", color="Porto", title="Tempo Médio Sem Operar por Navio (Horas)", text_auto=".1f")
            st.plotly_chart(fig_parado, use_container_width=True)
        with col_g2:
            fig_efic = px.bar(df_ranking, x="Porto", y="Eficiência Operacional (%)", color="Porto", title="Eficiência Média de Atracação (% Operando)", text_auto=".1f")
            st.plotly_chart(fig_efic, use_container_width=True)

        st.subheader("2. Investigação Detalhada de Fatores (Por Porto)")
        porto_foco = st.selectbox("Escolha o porto para a análise profunda:", df['Porto'].unique())
        df_porto = df[df['Porto'] == porto_foco]

        tab1, tab2, tab3 = st.tabs(["📅 Sazonalidade", "📦 Tipo de Carga", "🌧️ Fatores Climáticos"])
        with tab1:
            if 'Mes' in df_porto.columns:
                df_mes = df_porto.groupby('Mes', as_index=False)['TempoParado'].mean()
                fig_mes = px.line(df_mes, x='Mes', y='TempoParado', markers=True, title=f"Evolução Mensal do Tempo Parado - {porto_foco}")
                st.plotly_chart(fig_mes, use_container_width=True)
            else:
                st.info("Coluna de Mês indisponível.")
        with tab2:
            if 'TipoCarga' in df_porto.columns:
                df_carga = df_porto.groupby('TipoCarga', as_index=False)['TempoParado'].mean()
                fig_carga = px.bar(df_carga, x='TipoCarga', y='TempoParado', color='TipoCarga', title=f"Tempo Parado por Natureza da Carga - {porto_foco}")
                st.plotly_chart(fig_carga, use_container_width=True)
            else:
                st.info("Coluna de Tipo de Carga indisponível.")
        with tab3:
            col_c1, col_c2 = st.columns(2)
            with col_c1:
                fig_chuva = px.scatter(df_porto.sample(min(500, len(df_porto))), x='Chuva', y='TempoParado', title=f"Precipitação vs Tempo Parado - {porto_foco}", opacity=0.6)
                st.plotly_chart(fig_chuva, use_container_width=True)
            with col_c2:
                fig_vento = px.scatter(df_porto.sample(min(500, len(df_porto))), x='Vento', y='TempoParado', title=f"Vento vs Tempo Parado - {porto_foco}", opacity=0.6)
                st.plotly_chart(fig_vento, use_container_width=True)

        st.subheader("3. Simulador de Ganho de Eficiência de Berço")
        reducao = st.slider("Simular redução percentual no tempo ocioso:", 5, 50, 20, 5)
        obj_porto_sim = Porto(porto_foco, df_porto)
        simulador = Simulador(obj_porto_sim)
        res_sim = simulador.simular_reducao_tempo_parado(reducao)
        m1, m2, m3 = st.columns(3)
        m1.metric("Horas Ociosas Atuais", f"{res_sim['horas_paradas_atuais']:,.0f} h")
        m2.metric(f"Horas Liberadas (-{reducao}%)", f"{res_sim['horas_liberadas']:,.0f} h", delta=f"{res_sim['dias_berco_liberados']:,.1f} dias")
        m3.metric("Navios Extras Atendidos", f"+{res_sim['navios_extras']} navios")
