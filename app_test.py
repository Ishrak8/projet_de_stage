import os
import re
from typing import List, Optional, Tuple

import pandas as pd
import pyodbc
import streamlit as st
from base64 import b64encode
from llama_index.llms.ollama import Ollama


# -------- CONFIG ---------------

st.set_page_config(page_title="Assistant IA Textile", page_icon="🧵", layout="wide")

SQL_CONN_STR = os.getenv(
    "TEXTILE_SQL_CONN",
    "DRIVER={ODBC Driver 17 for SQL Server};"
    "SERVER=DESKTOP-8P2KDLK;"
    "DATABASE=Gestion_de_textile;"
    "UID=talend_user;"
    "PWD=Talend123!"
    
)

SCHEMA_TO_USE = "dbo"
ROW_LIMIT_DEFAULT = 300
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "mistral")
OLLAMA_TIMEOUT = int(os.getenv("OLLAMA_TIMEOUT", "300"))

# ----------- UI HELPERS --------

def set_sidebar_background(image_path: str, overlay_rgba=(255, 255, 255, 0.8)):
    try:
        with open(image_path, "rb") as f:
            encoded = b64encode(f.read()).decode()
    except Exception:
        return
    r, g, b, a = overlay_rgba
    st.markdown(
        f"""
        <style>
        [data-testid="stAppViewContainer"] > .main {{ background: rgba(255,255,255,0.95); }}
        [data-testid="stSidebar"] {{ position: relative; background: transparent; }}
        [data-testid="stSidebar"]::before {{
            content: ""; position: absolute; inset: 0;
            background: url("data:image/png;base64,{encoded}") center/cover no-repeat; opacity: 1;
        }}
        [data-testid="stSidebar"]::after {{
            content: ""; position: absolute; inset: 0; background: rgba({r},{g},{b},{a});
        }}
        [data-testid="stSidebar"] * {{ position: relative; z-index: 1; }}
        </style>
        """,
        unsafe_allow_html=True,
    )

def show_sidebar_logo(image_path: str, width_pct: int = 100, padding_px: int = 6, offset_top_px: int = -30):
    try:
        with open(image_path, "rb") as f:
            encoded = b64encode(f.read()).decode()
    except Exception:
        return
    st.sidebar.markdown(
        f"""
        <div style="width:100%;display:flex;justify-content:center;align-items:center;
                    padding:{padding_px}px 0;margin-top:{offset_top_px}px;">
            <img src="data:image/png;base64,{encoded}" style="max-width:{width_pct}%;height:auto;display:block;">
        </div>
        """,
        unsafe_allow_html=True,
    )

# --- Sidebar décor ---
set_sidebar_background(r"C:\Users\HP\Desktop\background.png")
show_sidebar_logo(r"C:\Users\HP\Desktop\logo11.png")

# ----------- SQL UTIL ----------

def get_sql_conn() -> Optional[pyodbc.Connection]:
    try:
        conn = pyodbc.connect(SQL_CONN_STR, autocommit=True)
        try:
            conn.timeout = 90  # côté client
        except Exception:
            pass
        return conn
    except Exception as e:
        st.error(f"Erreur de connexion SQL : {e}")
        return None

@st.cache_data(show_spinner=False)
def load_schema(schema: str = SCHEMA_TO_USE) -> pd.DataFrame:
    conn = get_sql_conn()
    if conn is None:
        return pd.DataFrame()
    sql = """
    SELECT
        c.TABLE_SCHEMA, c.TABLE_NAME, c.COLUMN_NAME,
        c.DATA_TYPE, c.IS_NULLABLE, c.CHARACTER_MAXIMUM_LENGTH
    FROM INFORMATION_SCHEMA.COLUMNS c
    WHERE c.TABLE_SCHEMA = ?
    ORDER BY c.TABLE_NAME, c.ORDINAL_POSITION;
    """
    df = pd.read_sql(sql, conn, params=[schema])
    conn.close()
    return df

def run_sql(sql: str) -> pd.DataFrame:
    conn = get_sql_conn()
    if conn is None:
        raise RuntimeError("Connexion SQL indisponible.")
    try:
        return pd.read_sql(sql, conn)
    finally:
        try: conn.close()
        except Exception: pass


# ----------- LLM INIT ----------

@st.cache_resource(show_spinner=False)
def init_llm() -> Ollama:
    threads = min(4, os.cpu_count() or 2)
    return Ollama(
        model=OLLAMA_MODEL,
        request_timeout=float(OLLAMA_TIMEOUT),
        additional_kwargs={
            "num_ctx": 1024,
            "temperature": 0.1,
            "num_thread": threads,
            "system": (
                "Tu es un assistant SQL francophone pour SQL Server. "
                "Ta sortie doit être uniquement UNE instruction SELECT valide. "
                "AUCUN commentaire/markdown/texte. "
                "INTERDIT: INSERT/UPDATE/DELETE/MERGE/CREATE/ALTER/DROP/TRUNCATE/EXEC, multi-statements. "
                f"S'il n'y a pas de limite explicite, ajoute TOP {ROW_LIMIT_DEFAULT}. "
                "Utilise le schéma [dbo] explicite."
            ),
        },
    )

llm = init_llm()


# -------- Garde-fous SQL -------

FORBIDDEN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|MERGE|CREATE|ALTER|DROP|TRUNCATE|EXEC|EXECUTE|GRANT|REVOKE|DENY|BACKUP|RESTORE)\b",
    re.IGNORECASE,
)

def extract_tables(sql: str) -> List[str]:
    tables = []
    for pat in [r"\bFROM\s+([A-Za-z0-9_\.\[\]]+)", r"\bJOIN\s+([A-Za-z0-9_\.\[\]]+)"]:
        for m in re.finditer(pat, sql, flags=re.IGNORECASE):
            token = m.group(1).split()[0].strip()
            token = token.replace("[dbo].", "").replace("dbo.", "")
            token = token.strip("[]")
            if "." in token:
                token = token.split(".")[-1]
            tables.append(token)
    return list(dict.fromkeys(tables))

# ---------- Détection de la limite demandée dans la question ----------
LIMIT_WORDS = [
    "top", "premier", "premiers", "1er", "1 ers", "derniers", "dernières",
    "plus", "meilleurs", "meilleures", "haut", "haut(x)", "les"
]
def requested_limit_from_question(q: str) -> Optional[int]:
    q = q.lower()
    m = re.search(r"(top\s+|les\s+|)\b(\d{1,3})\b\s*(premier|premiers|derniers|dernières|plus|meilleur|meilleures|meilleurs)?", q)
    if m:
        try:
            n = int(m.group(2))
            if 1 <= n <= 10000:
                return n
        except Exception:
            pass
    return None

def enforce_read_only_and_limit(sql: str, allowed_tables: List[str], requested_limit: Optional[int]) -> str:
    raw = sql.strip()

    # une seule instruction
    if ";" in raw.strip().rstrip(";"):
        raise ValueError("Requête multiple détectée (un seul statement autorisé).")
    # SELECT obligatoire
    if not re.match(r"^\s*SELECT\b", raw, flags=re.IGNORECASE):
        raise ValueError("La requête doit commencer par SELECT.")
    # Interdits
    if FORBIDDEN.search(raw):
        raise ValueError("Mot-clé interdit détecté (écriture/DDL).")
    # Tables autorisées 
    used = extract_tables(raw)
    if used:
        for t in used:
            if t and t not in allowed_tables:
                raise ValueError(f"Table non autorisée: {t}")

    # ---------------- enforce TOP ----------------
    target_limit = requested_limit if requested_limit else ROW_LIMIT_DEFAULT
    def _replace_top(match):
        return f"SELECT TOP {target_limit} "

    if re.search(r"^\s*SELECT\s+TOP\s+\d+\s+", raw, flags=re.IGNORECASE):
        raw = re.sub(r"^\s*SELECT\s+TOP\s+\d+\s+", _replace_top, raw, flags=re.IGNORECASE)
    else:
    
        raw = re.sub(r"^\s*SELECT\s+", f"SELECT TOP {target_limit} ", raw, flags=re.IGNORECASE)

    return raw.strip().rstrip(";")


# ---- Extraction SQL robuste ----

def extract_sql_from_text(text: str) -> str:
    if not text:
        return ""
    m = re.search(r"```sql(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"(SELECT[\s\S]+)$", text, flags=re.IGNORECASE)
    if m2:
        return m2.group(1).replace("```", "").strip()
    
    lines = []
    for line in text.splitlines():
        if re.match(r"^\s*(SELECT|WITH|--)", line, flags=re.IGNORECASE):
            lines.append(line)
    return "\n".join(lines).replace("```", "").strip()

# --------- Routage simple ------

def choose_table_by_keyword(df_schema: pd.DataFrame, keywords: List[str]) -> Optional[str]:
    tables = df_schema["TABLE_NAME"].unique().tolist()
    for k in keywords:
        cand = [t for t in tables if k.lower() in t.lower()]
        if cand:
            cand.sort(key=lambda x: (not x.lower().startswith("dim_"), x))
            return cand[0]
    return None

def simple_router(user_q: str, df_schema: pd.DataFrame) -> Optional[str]:
    q = user_q.lower()
    if any(w in q for w in ["combien", "nombre total", "nombre de", "total", "count"]):
        if "client" in q:
            t = choose_table_by_keyword(df_schema, ["Dim_Client", "Client"])
            if t: return f"SELECT COUNT(*) AS total_clients FROM [dbo].[{t}]"
        if "command" in q:
            t = choose_table_by_keyword(df_schema, ["Dim_Commande", "Fait_Commande", "Commande"])
            if t: return f"SELECT COUNT(*) AS total_commandes FROM [dbo].[{t}]"
        if any(w in q for w in ["produit", "article"]):
            t = choose_table_by_keyword(df_schema, ["Dim_Produit", "Produit", "Article"])
            if t: return f"SELECT COUNT(*) AS total_produits FROM [dbo].[{t}]"
    return None

# ---- Génération + Réparation ---
def llm_generate_sql(user_q: str, df_schema: pd.DataFrame) -> str:
    allowed_tables = sorted(df_schema["TABLE_NAME"].unique().tolist())
    schema_blocks = []
    for t in allowed_tables:
        sub = df_schema[df_schema["TABLE_NAME"] == t]
        cols = ", ".join(f"{r.COLUMN_NAME} {r.DATA_TYPE}" for _, r in sub.iterrows())
        schema_blocks.append(f"[dbo].[{t}]({cols})")
    schema_text = "\n".join(schema_blocks)

    prompt = (
        "Schéma SQL Server (tables et colonnes):\n" + schema_text +
        "\n\nConsignes:\n"
        f"- Retourne UNIQUEMENT une requête SELECT (une seule instruction), en utilisant [dbo].\n"
        f"- Si aucune limite n'est précisée, ajoute TOP {ROW_LIMIT_DEFAULT}.\n"
        "- N'ajoute AUCUN commentaire, ni explication, ni balises markdown.\n"
        "- Pas de DML/DDL/EXEC.\n\n"
        "Question utilisateur:\n" + user_q.strip()
    )
    raw = llm.complete(prompt).text.strip()
    return extract_sql_from_text(raw)

def generate_execute_with_repair(user_q: str, df_schema: pd.DataFrame) -> Tuple[pd.DataFrame, str]:
    requested_limit = requested_limit_from_question(user_q)
    routed = simple_router(user_q, df_schema)
    allowed_tables = df_schema["TABLE_NAME"].unique().tolist()

    if routed:
        sql_final = enforce_read_only_and_limit(routed, allowed_tables, requested_limit)
        return run_sql(sql_final), sql_final

    attempts, last_err, sql_candidate = 0, "", ""
    while attempts < 3:
        if attempts == 0:
            sql_candidate = llm_generate_sql(user_q, df_schema)
        else:
            repair_prompt = (
                "La requête ci-dessous a échoué. Corrige-la strictement.\n"
                "- UNE seule instruction SELECT\n"
                f"- Si aucune limite explicite, impose TOP {requested_limit or ROW_LIMIT_DEFAULT}\n"
                "- Pas de texte ni markdown, retourne uniquement la SQL\n\n"
                f"Erreur: {last_err}\n\n"
                f"Requête:\n{sql_candidate}"
            )
            sql_candidate = extract_sql_from_text(llm.complete(repair_prompt).text.strip())

        try:
            sql_final = enforce_read_only_and_limit(sql_candidate, allowed_tables, requested_limit)
            df = run_sql(sql_final)
            return df, sql_final
        except Exception as e:
            last_err = str(e)
            attempts += 1

    raise RuntimeError(f"Impossible d'exécuter une requête valide. Dernière erreur: {last_err}")


# -------------- UI --------------

if "history" not in st.session_state:
    st.session_state.history = []

st.title("🧠 Assistant IA – Gestion Textile")
st.caption("Explore les données et pose des questions à l’IA textile.")

df_schema = load_schema()

with st.sidebar:
    st.markdown("### ⚙️ Options")
    show_summary = st.checkbox("Afficher un petit résumé automatique des résultats", value=True)
    dev_mode = st.checkbox("Afficher la SQL générée", value=False)

    st.markdown("### ")
    with st.expander("📦 Data", expanded=True):
        if df_schema.empty:
            st.warning("Schéma indisponible.")
            selected_table = None
        else:
            tables = sorted(df_schema['TABLE_NAME'].unique().tolist())
            default_idx = tables.index("Fait_Commande") if "Fait_Commande" in tables else 0
            selected_table = st.selectbox("📚 Table à explorer", [f"[dbo].[{t}]" for t in tables], index=default_idx)

# Onglets
tab_chat, tab_hist = st.tabs(["💬 Chat IA", "🕓 Historique"])

with tab_chat:
    st.markdown(
        """
        <div style="font-size:14px;font-weight:600;display:flex;align-items:center;margin-top:10px;margin-bottom:6px;">
            <span style="margin-right:6px;">📄</span> Pose ta question :
        </div>
        """,
        unsafe_allow_html=True,
    )
    user_q = st.text_input("", placeholder="Ex. : Quelles sont les commandes en retard ?")

    if user_q:
        with st.spinner("⏳ L’IA réfléchit..."):
            try:
                df, sql_used = generate_execute_with_repair(user_q, df_schema)

                # Historique (question + résumé)
                st.session_state.history.append(("👤", user_q))
                st.session_state.history.append(("🤖", f"[Tableau] {len(df)} ligne(s)"))

                st.success("✅ Réponse de l'assistant :")
                st.dataframe(df, use_container_width=True, hide_index=True)

                if show_summary:
                    st.markdown("Résumé descriptif ")
                    st.write(f"- **Nombre de lignes** : {len(df)}")
                    cols = ", ".join(df.columns.tolist())
                    st.write(f"- **Colonnes** : {cols[:300]}{'…' if len(cols) > 300 else ''}")

                if dev_mode:
                    st.code(sql_used, language="sql")

            except Exception as e:
                st.error(f"Erreur : {str(e)}")

with tab_hist:
    if st.session_state.history:
        st.markdown("---")
        st.subheader("🕓 Historique de conversation")
        for sender, msg in st.session_state.history:
            st.markdown(f"**{sender}** : {msg}")

        st.markdown("---")
        with st.expander("🧹 Gérer l'historique"):
            st.caption("Coche les questions à supprimer")
            to_delete = []
            for i, (sender, msg) in enumerate(st.session_state.history):
                if sender == "👤":
                    preview = (msg[:80] + "…") if len(msg) > 80 else msg
                    if st.checkbox(f"Question #{i} : {preview}", key=f"del_{i}"):
                        to_delete.append(i)
            if st.button("Supprimer la sélection"):
                if not to_delete:
                    st.info("Aucune question cochée.")
                else:
                    to_delete_sorted = sorted(to_delete, reverse=True)
                    removed = 0
                    for qi in to_delete_sorted:
                        if 0 <= qi < len(st.session_state.history):
                            st.session_state.history.pop(qi)
                            removed += 1
                            if qi < len(st.session_state.history) and st.session_state.history[qi][0] == "🤖":
                                st.session_state.history.pop(qi)
                    st.success(f"{removed} question(s) supprimée(s).")
            st.markdown("---")
            if st.button("Tout effacer l'historique"):
                st.session_state.history = []
                st.success("Historique entièrement effacé.")
    else:
        st.info("Aucun échange pour l’instant. Posez une question dans l’onglet **💬 Chat IA**.")
