import json
import os
from pathlib import Path
import re
import sys
import zipfile
import numpy as np
import pandas as pd
from scipy import stats, optimize
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.style.use('ggplot')

BASE_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()


def _resolver_ruta(ruta_str: str) -> Path:
    p = Path(ruta_str)
    if p.is_absolute() and p.exists():
        return p
    if (Path.cwd() / p).exists():
        return Path.cwd() / p
    if (BASE_DIR / p).exists():
        return BASE_DIR / p
    for candidato in BASE_DIR.rglob(p.name):
        if candidato.is_file():
            return candidato
    return p


def _correlacion_ponderada(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    """Calcula la correlación lineal de Pearson ponderada por pesos w > 0."""
    w_norm = w / np.sum(w)
    mx = np.sum(w_norm * x)
    my = np.sum(w_norm * y)
    cov_xy = np.sum(w_norm * (x - mx) * (y - my))
    var_x = np.sum(w_norm * (x - mx) ** 2)
    var_y = np.sum(w_norm * (y - my) ** 2)
    return float(cov_xy / np.sqrt(var_x * var_y))


# ==============================================================================
# BLOQUE 1 — FASE 1: EXTRACCIÓN, VERIFICACIÓN Y ALMACENAMIENTO DE DATOS
# ==============================================================================
ruta_catalogo = _resolver_ruta('e00003801-resultados-electorales.csv')
if ruta_catalogo.exists():
    catalogo = pd.read_csv(ruta_catalogo)
    print(f"📂 Catálogo verificado: {catalogo['IDENTIFICADOR'].iloc[0]} ({catalogo['ÓRGANO PUBLICADOR'].iloc[0]})")

ruta_pdf = _resolver_ruta('es-ES.pdf')
if ruta_pdf.exists():
    try:
        import pypdf
        lector = pypdf.PdfReader(str(ruta_pdf))
        print(f"📄 Informe oficial cargado: '{ruta_pdf.name}' ({len(lector.pages)} páginas - Elecciones Generales 29N 2026)")
    except ImportError:
        print(
            f"📄 Archivo '{ruta_pdf.name}' detectado, pero falta 'pypdf'. "
            f"Instálalo con:\n   & \"{sys.executable}\" -m pip install pypdf"
        )

# Datos oficiales registrados del Informe de Resultados Provisionales (Congreso 29N 2026 - Págs. 37-56)
# Nota: En Navarra, UPN-PP obtuvo 2 escaños (118.540 votos), incluidos en Escanos_PP (132 PP + 2 UPN-PP = 134).
datos = {
    'Comunidad_Autonoma': [
        'Andalucía', 'Aragón', 'Canarias', 'Cantabria', 'Castilla y León',
        'Castilla-La Mancha', 'Catalunya', 'Ceuta', 'Melilla', 'Comunidad de Madrid',
        'Navarra', 'Comunitat Valenciana', 'Extremadura', 'Galicia', 'Illes Balears',
        'La Rioja', 'País Vasco', 'Principado de Asturias', 'Región de Murcia'
    ],
    'Diputados_Totales': [60, 13, 15, 5, 31, 21, 48, 1, 1, 38, 5, 33, 9, 23, 8, 4, 18, 7, 10],
    'Participacion_2026_Pct': [78.90, 80.44, 73.69, 81.19, 80.95, 81.57, 77.24, 74.03, 70.61, 83.03, 79.96, 81.05, 79.74, 79.61, 72.67, 81.99, 79.72, 78.91, 80.23],
    'Participacion_2023_Pct': [66.60, 70.71, 58.18, 69.93, 69.40, 72.99, 62.68, 53.18, 45.23, 69.66, 66.37, 71.50, 71.66, 61.41, 61.32, 70.19, 65.08, 62.89, 68.67],
    'Votantes_2026': [5155004, 801695, 1234716, 384233, 1553723, 1296516, 4312094, 46088, 40335, 4182646, 400084, 3018338, 685889, 1765504, 602136, 195570, 1377783, 659247, 882247],
    'Abstencion_2026': [1378458, 194883, 440690, 88981, 365568, 292842, 1270077, 16165, 16785, 854293, 100225, 705475, 174175, 452001, 226422, 42931, 350412, 176170, 217395],
    'Votantes_2023': [4442464, 721119, 1035689, 355145, 1446315, 1161824, 3575234, 33674, 27649, 3639500, 345095, 2671610, 637980, 1651086, 508233, 176945, 1164447, 603183, 755255],
    'Abstencion_2023': [2227177, 298684, 744410, 152673, 637421, 429903, 2128550, 29636, 33469, 1585061, 174823, 1064871, 252213, 1037541, 320522, 75146, 624623, 355840, 344448],
    'Votos_PP_Pct': [34.41, 36.61, 28.89, 43.37, 42.98, 39.38, 16.57, 44.65, 38.29, 40.04, 29.92, 34.23, 38.68, 42.65, 34.54, 39.19, 14.07, 33.86, 40.39],
    'Votos_PSOE_Pct': [27.94, 28.60, 29.44, 34.68, 33.20, 32.40, 29.41, 37.68, 50.01, 25.19, 31.69, 27.21, 37.87, 29.48, 27.43, 36.82, 27.58, 32.94, 26.30],
    'Votos_VOX_Pct': [19.92, 18.63, 19.28, 16.58, 16.93, 21.70, 10.89, 15.14, 9.20, 16.14, 8.08, 20.22, 17.01, 7.15, 20.25, 17.65, 3.46, 17.75, 24.92],
    'Escanos_PP': [23, 6, 4, 2, 17, 9, 9, 1, 0, 17, 2, 13, 4, 13, 3, 2, 2, 3, 4],
    'Escanos_PSOE': [19, 4, 6, 2, 12, 7, 15, 0, 1, 10, 2, 10, 4, 7, 2, 2, 7, 3, 3],
    'Escanos_VOX': [14, 2, 3, 1, 2, 5, 5, 0, 0, 6, 0, 7, 1, 0, 2, 0, 0, 1, 3],
    'Escanos_Otros': [4, 1, 2, 0, 0, 0, 19, 0, 0, 5, 1, 3, 0, 3, 1, 0, 9, 0, 0]
}

df = pd.DataFrame(datos)

# ==============================================================================
# BLOQUE 1 — FASE 2: VERIFICACIÓN DE INTEGRIDAD Y ANÁLISIS ESTADÍSTICO
# ==============================================================================
total_escanos = int(df[['Escanos_PP', 'Escanos_PSOE', 'Escanos_VOX', 'Escanos_Otros']].sum().sum())
assert total_escanos == 350, f"Error en el total de escaños: {total_escanos}"

df['Censo_2026'] = df['Votantes_2026'] + df['Abstencion_2026']
df['Censo_2023'] = df['Votantes_2023'] + df['Abstencion_2023']

df['Participacion_2026_Exacta_Pct'] = 100.0 * df['Votantes_2026'] / df['Censo_2026']
df['Abstencion_2026_Exacta_Pct'] = 100.0 * df['Abstencion_2026'] / df['Censo_2026']
df['Participacion_2023_Exacta_Pct'] = 100.0 * df['Votantes_2023'] / df['Censo_2023']

max_diff_2026 = float(np.max(np.abs(df['Participacion_2026_Exacta_Pct'] - df['Participacion_2026_Pct'])))
assert max_diff_2026 < 0.015, f"Discrepancia inesperada en participación 2026: {max_diff_2026:.4f} p.p."

tot_votantes_2026 = int(df['Votantes_2026'].sum())
tot_abstencion_2026 = int(df['Abstencion_2026'].sum())
tot_censo_2026 = int(df['Censo_2026'].sum())
participacion_nacional_2026 = 100.0 * tot_votantes_2026 / tot_censo_2026

tot_votantes_2023 = int(df['Votantes_2023'].sum())
tot_censo_2023 = int(df['Censo_2023'].sum())
participacion_nacional_2023 = 100.0 * tot_votantes_2023 / tot_censo_2023
variacion_nacional_pp = participacion_nacional_2026 - participacion_nacional_2023

assert tot_votantes_2026 == 28_593_848, f"Votantes nacionales 2026 incorrectos: {tot_votantes_2026}"
assert tot_abstencion_2026 == 7_363_948, f"Abstención nacional 2026 incorrecta: {tot_abstencion_2026}"

df['Variacion_Participacion_pp'] = df['Participacion_2026_Exacta_Pct'] - df['Participacion_2023_Exacta_Pct']
df['Bloque_Derecha_Pct'] = df['Votos_PP_Pct'] + df['Votos_VOX_Pct']
df['Nivel_Movilizacion'] = np.where(
    df['Participacion_2026_Pct'] >= 81.0, 'Muy Alta',
    np.where(df['Participacion_2026_Pct'] >= 78.0, 'Alta', 'Moderada')
)

df.to_csv('datos_elecciones_29n_2026.csv', index=False)
print("✅ Dataset electoral 29N verificado y guardado en 'datos_elecciones_29n_2026.csv'.\n")

print("--- AGREGADOS NACIONALES PONDERADOS POR CENSO (ESPAÑA 29N 2026) ---")
print(f"Censo electoral 2026: {tot_censo_2026:,} | Votantes: {tot_votantes_2026:,} | Abstención: {tot_abstencion_2026:,}")
print(f"Participación nacional 2026 (ponderada): {participacion_nacional_2026:.2f}% (2023: {participacion_nacional_2023:.2f}% | Variación: +{variacion_nacional_pp:.2f} p.p.)\n")

print("--- RESUMEN ESTADÍSTICO TERRITORIAL NO PONDERADO (N = 19 CCAA / CIUDADES AUTÓNOMAS) ---")
cols_resumen = ['Participacion_2026_Exacta_Pct', 'Variacion_Participacion_pp', 'Votos_PP_Pct', 'Votos_PSOE_Pct', 'Votos_VOX_Pct']
print(df[cols_resumen].describe().round(2))

print("\n--- TOP 5 TERRITORIOS CON MAYOR PARTICIPACIÓN ELECTORAL (29N) ---")
top_participacion = df.sort_values(by='Participacion_2026_Exacta_Pct', ascending=False)
print(top_participacion[['Comunidad_Autonoma', 'Participacion_2026_Pct', 'Participacion_2023_Pct', 'Variacion_Participacion_pp', 'Nivel_Movilizacion']].head(5).round(2).to_string(index=False))

r_subida, p_subida = stats.pearsonr(df['Participacion_2026_Exacta_Pct'], df['Variacion_Participacion_pp'])
rho_subida, prho_subida = stats.spearmanr(df['Participacion_2026_Exacta_Pct'], df['Variacion_Participacion_pp'])
rw_subida = _correlacion_ponderada(
    df['Participacion_2026_Exacta_Pct'].to_numpy(),
    df['Variacion_Participacion_pp'].to_numpy(),
    df['Censo_2026'].to_numpy(dtype=float)
)

r_bloque, p_bloque = stats.pearsonr(df['Participacion_2026_Exacta_Pct'], df['Bloque_Derecha_Pct'])
rho_bloque, prho_bloque = stats.spearmanr(df['Participacion_2026_Exacta_Pct'], df['Bloque_Derecha_Pct'])
rw_bloque = _correlacion_ponderada(
    df['Participacion_2026_Exacta_Pct'].to_numpy(),
    df['Bloque_Derecha_Pct'].to_numpy(),
    df['Censo_2026'].to_numpy(dtype=float)
)

print(f"\n📊 Correlación Participación 2026 vs. Subida 2023 -> Pearson r = {r_subida:.3f} (p = {p_subida:.3f}) | Spearman rho = {rho_subida:.3f} (p = {prho_subida:.3f}) | Ponderada censo r_w = {rw_subida:.3f}")
print(f"📊 Correlación Participación 2026 vs. Bloque PP+VOX -> Pearson r = {r_bloque:.3f} (p = {p_bloque:.3f}) | Spearman rho = {rho_bloque:.3f} (p = {prho_bloque:.3f}) | Ponderada censo r_w = {rw_bloque:.3f}")

# ==============================================================================
# BLOQUE 1 — FASE 3: VISUALIZACIÓN (FIGURA 5.1)
# ==============================================================================
paleta_colores = {'Muy Alta': '#2ca02c', 'Alta': '#1f77b4', 'Moderada': '#ff7f0e'}

fig, axes = plt.subplots(1, 2, figsize=(16.5, 7.2))
fig.suptitle('Análisis de las Elecciones Generales 29N en España (Datos Oficiales Ministerio del Interior)', fontsize=15, fontweight='bold')

top_plot = top_participacion.iloc[::-1]
colores_barras = top_plot['Nivel_Movilizacion'].map(paleta_colores)

axes[0].barh(
    top_plot['Comunidad_Autonoma'],
    top_plot['Participacion_2026_Exacta_Pct'],
    color=colores_barras,
    height=0.65
)
axes[0].axvline(participacion_nacional_2026, color='black', linestyle='--')
axes[0].set_xlim(60, 88)
axes[0].set_title('Participación Electoral por Territorio (%)', fontsize=12)
axes[0].set_xlabel('Participación 2026 (%)')

elementos_leyenda = [
    Line2D([0], [0], color='black', linestyle='--', label=f'Media Nacional Ponderada 29N ({participacion_nacional_2026:.2f}%)'),
    plt.Rectangle((0, 0), 1, 1, color='#2ca02c', label='Muy Alta (≥ 81%)'),
    plt.Rectangle((0, 0), 1, 1, color='#1f77b4', label='Alta (78% - 80,9%)'),
    plt.Rectangle((0, 0), 1, 1, color='#ff7f0e', label='Moderada (< 78%)')
]
axes[0].legend(handles=elementos_leyenda, title='Movilización', loc='lower right', facecolor='white', framealpha=0.9)

colores_puntos = df['Nivel_Movilizacion'].map(paleta_colores)
tamanos_puntos = df['Diputados_Totales'] * 9 + 70

axes[1].scatter(
    df['Participacion_2026_Exacta_Pct'],
    df['Variacion_Participacion_pp'],
    s=tamanos_puntos,
    c=colores_puntos,
    alpha=0.85,
    edgecolors='white',
    linewidth=1.2,
    zorder=3
)

# Desplazamientos en puntos (offset points) para evitar solapamientos en el clúster denso
ajustes_etiquetas_pt = {
    'Melilla': (8, -3),
    'Illes Balears': (8, -3),
    'Canarias': (8, -3),
    'Ceuta': (8, -3),
    'Catalunya': (-52, 6),
    'Andalucía': (-56, -12),
    'Principado de Asturias': (-92, 6),
    'Galicia': (8, 4),
    'País Vasco': (-58, 8),
    'Extremadura': (-66, -10),
    'Navarra': (10, 6),
    'Región de Murcia': (-86, 10),
    'Aragón': (-44, 10),
    'Castilla y León': (-18, 24),
    'Comunitat Valenciana': (10, -12),
    'Cantabria': (12, -16),
    'Castilla-La Mancha': (10, -14),
    'La Rioja': (12, 8),
    'Comunidad de Madrid': (-78, 14),
}

for i in range(df.shape[0]):
    nombre = df['Comunidad_Autonoma'].iloc[i]
    x_val = float(df['Participacion_2026_Exacta_Pct'].iloc[i])
    y_val = float(df['Variacion_Participacion_pp'].iloc[i])
    dx_pt, dy_pt = ajustes_etiquetas_pt.get(nombre, (8, 0))
    axes[1].annotate(
        nombre,
        xy=(x_val, y_val),
        xytext=(dx_pt, dy_pt),
        textcoords='offset points',
        fontsize=8.3,
        arrowprops=dict(arrowstyle='-', color='#555555', lw=0.7, alpha=0.65),
        zorder=4
    )

axes[1].set_xlim(69.2, 86.2)
axes[1].set_ylim(6.2, 27.2)
axes[1].set_title('Participación 2026 (%) vs. Incremento sobre 2023 (p.p.)', fontsize=12)
axes[1].set_xlabel('Participación 29N 2026 (%)')
axes[1].set_ylabel('Variación respecto a 23J 2023 (puntos porcentuales)')

os.makedirs("anexo_c_figuras", exist_ok=True)
plt.tight_layout()
plt.savefig(os.path.join("anexo_c_figuras", "fig_5_1_analisis_29n.png"), dpi=300)
plt.show()
plt.close(fig)


# ==============================================================================
# BLOQUE 2: SECCIÓN 5.2 — SIMULACIÓN CANÓNICA (q=5), LTR 29N Y CONTRASTE ESTADÍSTICO
# ==============================================================================
def _logsumexp(x: np.ndarray) -> float:
    m = np.max(x)
    return float(m + np.log(np.sum(np.exp(x - m))))


def _probs_from_energies(energies: np.ndarray, beta: float = 1.0) -> np.ndarray:
    lw = -beta * np.asarray(energies, dtype=float)
    lw -= np.max(lw)
    w = np.exp(lw)
    return w / np.sum(w)


def lnZ_q5_single(beta: float, energies: np.ndarray) -> float:
    return _logsumexp(-beta * np.asarray(energies, dtype=float))


def verificar_termodinamica_q5(
    energies: np.ndarray = np.array([-1.20, -0.90, -0.35, 0.35, 0.85]),
    beta: float = 1.10,
    dbeta: float = 1e-6,
    ns_list: tuple = (10, 100, 1000, 100_000),
    n_replicas_mc: int = 1000,
    seed: int = 29112026,
) -> dict:
    """
    Verifica <H> = -d(ln Z)/d(beta), S/k_B, la curva analítica exacta de aditividad
    y el muestreo estocástico real por Monte Carlo (Multinomial) para cada tamaño N.
    """
    energies = np.asarray(energies, dtype=float)
    probs = _probs_from_energies(energies, beta)
    mean_e1 = float(np.sum(probs * energies))
    var_e1 = float(np.sum(probs * (energies - mean_e1) ** 2))
    std_e1 = float(np.sqrt(var_e1))
    lnZ_1 = lnZ_q5_single(beta, energies)
    S_over_k_1 = lnZ_1 + beta * mean_e1

    dlnZ_dbeta_num = (
        lnZ_q5_single(beta + dbeta, energies) - lnZ_q5_single(beta - dbeta, energies)
    ) / (2.0 * dbeta)
    mean_e1_num = -dlnZ_dbeta_num
    abs_err_deriv = abs(mean_e1 - mean_e1_num)

    rng = np.random.default_rng(seed)
    filas_n = []
    for n in ns_list:
        mean_hn_ana = n * mean_e1
        std_hn_ana = np.sqrt(n) * std_e1
        rel_fluc_ana = std_hn_ana / abs(mean_hn_ana) if mean_hn_ana != 0 else np.nan
        sn_over_k = n * S_over_k_1

        conteos_mc = rng.multinomial(n, probs, size=n_replicas_mc)
        h_tot_mc = conteos_mc @ energies
        mean_hn_mc = float(np.mean(h_tot_mc))
        std_hn_mc = float(np.std(h_tot_mc, ddof=1))
        rel_fluc_mc = std_hn_mc / abs(mean_hn_mc) if mean_hn_mc != 0 else np.nan

        filas_n.append({
            "N": int(n),
            "ln_Z_N": float(n * lnZ_1),
            "H_medio_analitico": float(mean_hn_ana),
            "H_medio_MC": mean_hn_mc,
            "Delta_star_H_analitico": float(std_hn_ana),
            "Delta_star_H_MC": std_hn_mc,
            "Fluc_relativa_analitica": float(rel_fluc_ana),
            "Fluc_relativa_MC": float(rel_fluc_mc),
            "S_over_kB": float(sn_over_k),
        })

    df_escalado = pd.DataFrame(filas_n)
    return {
        "beta": beta,
        "energies": energies,
        "probs_q5": probs,
        "lnZ_1": lnZ_1,
        "H_medio_1_directo": mean_e1,
        "H_medio_1_deriv_centrada": mean_e1_num,
        "error_derivada": abs_err_deriv,
        "S_over_kB_1": S_over_k_1,
        "n_replicas_mc": n_replicas_mc,
        "df_escalado": df_escalado,
    }


def _iterar_paginas_pdf(ruta_pdf: Path):
    """Generador que extrae texto página a página priorizando PyMuPDF (C, ~1s) sobre pypdf."""
    try:
        import fitz  # PyMuPDF (ultrarrápido en C)
        with fitz.open(str(ruta_pdf)) as doc:
            total = len(doc)
            print(f"⚡ Extrayendo {total} páginas de '{ruta_pdf.name}' con PyMuPDF...")
            for idx, page in enumerate(doc):
                yield idx, total, (page.get_text("text") or "").replace("\xa0", " ")
        return
    except ImportError:
        pass

    try:
        import pypdf
        reader = pypdf.PdfReader(str(ruta_pdf))
        total = len(reader.pages)
        print(f"⏳ Extrayendo {total} páginas de '{ruta_pdf.name}' con pypdf (puede tardar 2-3 min la primera vez; se guardará caché)...")
        for idx, page in enumerate(reader.pages):
            if (idx + 1) % 100 == 0 or (idx + 1) == total:
                print(f"   ... página {idx + 1}/{total}")
            yield idx, total, (page.extract_text() or "").replace("\xa0", " ")
        return
    except ImportError:
        pass

    raise ImportError(
        "No hay lector PDF instalado. Instala pymupdf (recomendado) o pypdf:\n"
        f"   & \"{sys.executable}\" -m pip install pymupdf"
    )


def _ajustar_canonico_espacial_q5(
    votos_q5: np.ndarray,
    x_ideol: np.ndarray,
    grado: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Ajusta por MLE un modelo canónico de energías parametrizadas en el eje ideológico:
      grado=1 -> epsilon_a = theta_1 * x_a  (k=1 parámetro)
      grado=2 -> epsilon_a = theta_1 * x_a + theta_2 * x_a^2  (k=2 parámetros)
    """
    if grado == 1:
        X = x_ideol[:, None]
    elif grado == 2:
        X = np.column_stack([x_ideol, x_ideol ** 2])
    else:
        raise ValueError("grado debe ser 1 o 2.")

    def neg_loglik(theta: np.ndarray) -> float:
        probs = _probs_from_energies(X @ theta, beta=1.0)
        return -float(np.sum(votos_q5 * np.log(np.clip(probs, 1e-15, 1.0))))

    res = optimize.minimize(neg_loglik, x0=np.zeros(grado, dtype=float), method="BFGS")
    theta_hat = res.x
    probs_hat = _probs_from_energies(X @ theta_hat, beta=1.0)
    return theta_hat, probs_hat


def extraer_municipios_29n_pdf(
    pdf_path: str = "es-ES.pdf",
    cache_csv: str = "municipios_29n_2026.csv",
    forzar_relectura: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """
    Extrae Participación (N_+) y Abstención (N_-) por municipio desde es-ES.pdf
    (solo bloque Congreso, excluyendo desgloses inframunicipales por distritos)
    y guarda caché CSV para ejecuciones posteriores.
    """
    ruta_cache = BASE_DIR / cache_csv
    if ruta_cache.exists() and not forzar_relectura:
        df_muni = pd.read_csv(ruta_cache)
        vot_muestra = int(df_muni["N_plus"].sum()) if "N_plus" in df_muni.columns else 0
        abst_muestra = int(df_muni["N_minus"].sum()) if "N_minus" in df_muni.columns else 0
        meta = {
            "ruta_pdf": str(ruta_cache),
            "paginas_municipales": int(df_muni["pagina"].nunique()) if "pagina" in df_muni.columns else 0,
            "paginas_distritos_omitidas": None,
            "municipios_validos": int(len(df_muni)),
            "municipios_excluidos_cero_abstencion": 0,
            "votantes_muestra_ltr": vot_muestra,
            "abstencion_muestra_ltr": abst_muestra,
            "cobertura_votantes_nacional_pct": round(100.0 * vot_muestra / 28_593_848, 2),
        }
        print(
            f"⚡ Caché municipal cargada: {len(df_muni)} municipios desde '{ruta_cache.name}' "
            f"(cobertura: {meta['cobertura_votantes_nacional_pct']:.2f}% del voto nacional; "
            f"excluye capitales desglosadas por distritos)."
        )
        return df_muni, meta

    ruta_pdf = _resolver_ruta(pdf_path)
    meta = {
        "ruta_pdf": str(ruta_pdf),
        "paginas_municipales": 0,
        "paginas_distritos_omitidas": 0,
        "municipios_validos": 0,
        "municipios_excluidos_cero_abstencion": 0,
        "votantes_muestra_ltr": 0,
        "abstencion_muestra_ltr": 0,
        "cobertura_votantes_nacional_pct": 0.0,
    }
    if not ruta_pdf.exists():
        print(f"[AVISO] No se encontró el informe PDF municipal: {ruta_pdf}")
        return pd.DataFrame(), meta

    registros = []
    patron_entero_pct = re.compile(r"(\d{1,3}(?:\.\d{3})*)\s+\d{1,3},\d{2}\s*%")
    provincias_cerradas: set[str] = set()
    provincia_actual: str | None = None

    try:
        for idx, _total, txt in _iterar_paginas_pdf(ruta_pdf):
            if "Municipios de " not in txt:
                continue
            if "SENADO" in txt.upper():
                break
            if "Distritos de " in txt:
                meta["paginas_distritos_omitidas"] += 1
                continue
            if "Participación" not in txt or "Abstención" not in txt:
                continue

            m_prov = re.search(r"Municipios de ([^\n\r]+)", txt)
            prov = m_prov.group(1).strip() if m_prov else f"Pag_{idx + 1}"

            if prov != provincia_actual:
                if provincia_actual is not None:
                    provincias_cerradas.add(provincia_actual)
                if prov in provincias_cerradas:
                    break
                provincia_actual = prov

            lineas_part = [ln for ln in txt.splitlines() if ln.strip().startswith("Participación")]
            lineas_abst = [ln for ln in txt.splitlines() if ln.strip().startswith("Abstención")]

            if len(lineas_part) != len(lineas_abst):
                print(
                    f"[AVISO] Página {idx + 1} ({prov}) omitida por desalineación "
                    f"({len(lineas_part)} filas Participación vs {len(lineas_abst)} Abstención)."
                )
                continue

            meta["paginas_municipales"] += 1

            for b_idx, (lp, la) in enumerate(zip(lineas_part, lineas_abst)):
                nums_p = patron_entero_pct.findall(lp)
                nums_a = patron_entero_pct.findall(la)
                if len(nums_p) != len(nums_a):
                    continue
                for k, (np_str, na_str) in enumerate(zip(nums_p, nums_a)):
                    n_plus = int(np_str.replace(".", ""))
                    n_minus = int(na_str.replace(".", ""))
                    if n_plus > 0 and n_minus > 0:
                        registros.append({
                            "provincia": prov,
                            "pagina": idx + 1,
                            "bloque_pag": b_idx,
                            "col": k,
                            "N_plus": n_plus,
                            "N_minus": n_minus,
                            "tau_c": float(np.log(n_plus / n_minus)),
                        })
                    elif n_plus > 0 and n_minus == 0:
                        meta["municipios_excluidos_cero_abstencion"] += 1
    except ImportError as exc:
        print(f"[AVISO] {exc}")
        return pd.DataFrame(), meta

    df_muni = pd.DataFrame(registros)
    if not df_muni.empty:
        df_muni = df_muni.drop_duplicates(
            subset=["provincia", "pagina", "bloque_pag", "col"]
        ).reset_index(drop=True)
        vot_muestra = int(df_muni["N_plus"].sum())
        abst_muestra = int(df_muni["N_minus"].sum())
        meta["municipios_validos"] = int(len(df_muni))
        meta["votantes_muestra_ltr"] = vot_muestra
        meta["abstencion_muestra_ltr"] = abst_muestra
        meta["cobertura_votantes_nacional_pct"] = round(100.0 * vot_muestra / 28_593_848, 2)

        df_muni.to_csv(ruta_cache, index=False)
        print(
            f"✅ Extracción completada y guardada en '{ruta_cache.name}': {len(df_muni)} municipios válidos "
            f"(cobertura: {meta['cobertura_votantes_nacional_pct']:.2f}% del voto nacional; "
            f"{meta['paginas_distritos_omitidas']} páginas de distritos omitidas)."
        )
    return df_muni, meta


def _obtener_totales_nacionales_q5(
    votos_4_bloques: np.ndarray,
    csv_ccaa_path: str = "datos_elecciones_29n_2026.csv",
) -> tuple[float, str, str]:
    """
    Cierra la 5ª categoría de q=5 sincronizada exactamente con el total nacional
    de votantes verificado en el Bloque 1 (28.593.848).
    """
    suma_4 = float(np.sum(votos_4_bloques))
    ruta_ccaa = _resolver_ruta(csv_ccaa_path)
    if ruta_ccaa.exists():
        df_ccaa = pd.read_csv(ruta_ccaa)
        tot_votantes = float(df_ccaa["Votantes_2026"].sum())
    else:
        tot_votantes = 28_593_848.0

    assert int(round(tot_votantes)) == 28_593_848, (
        f"Descuadre con el total nacional del Bloque 1: {tot_votantes:.0f} != 28593848"
    )
    assert tot_votantes > suma_4, "La suma de los 4 bloques supera el total de votantes."
    return tot_votantes, "Resto+Blanco+Nulos", "Votantes totales Bloque 1 (28.593.848)"


def _estadistico_ks_1muestra(datos: np.ndarray, cdf_vals_ordenados: np.ndarray) -> float:
    """Calcula el estadístico D_n de Kolmogorov-Smirnov a partir de la CDF evaluada en datos ordenados."""
    n = len(datos)
    i = np.arange(1, n + 1, dtype=float)
    d_plus = float(np.max(i / n - cdf_vals_ordenados))
    d_minus = float(np.max(cdf_vals_ordenados - (i - 1.0) / n))
    return max(d_plus, d_minus)


def _ks_bootstrap_parametrico(
    tau: np.ndarray,
    familia: str,
    params_mle: tuple[float, ...],
    n_boot: int = 500,
    seed: int = 29112026,
) -> tuple[float, float]:
    """
    Calcula (D_obs, p_valor_bootstrap) corrigiendo el sesgo de Lilliefors mediante
    reestimación MLE en cada réplica sintética.
    """
    n = len(tau)
    tau_ord = np.sort(tau)
    rng = np.random.default_rng(seed)

    if familia == "norm":
        mu0, sd0 = params_mle
        d_obs = _estadistico_ks_1muestra(tau_ord, stats.norm.cdf(tau_ord, loc=mu0, scale=sd0))
        sim = rng.normal(loc=mu0, scale=sd0, size=(n_boot, n))
        sim.sort(axis=1)
        mu_b = np.mean(sim, axis=1, keepdims=True)
        sd_b = np.std(sim, axis=1, ddof=0, keepdims=True)
        cdf_b = stats.norm.cdf((sim - mu_b) / sd_b)
        i = np.arange(1, n + 1, dtype=float)[None, :]
        d_boot = np.maximum(
            np.max(i / n - cdf_b, axis=1),
            np.max(cdf_b - (i - 1.0) / n, axis=1),
        )
    elif familia == "skewnorm":
        a0, loc0, sc0 = params_mle
        d_obs = _estadistico_ks_1muestra(
            tau_ord, stats.skewnorm.cdf(tau_ord, a=a0, loc=loc0, scale=sc0)
        )
        d_boot = np.empty(n_boot, dtype=float)
        for b in range(n_boot):
            sim_b = stats.skewnorm.rvs(a=a0, loc=loc0, scale=sc0, size=n, random_state=rng)
            a_b, loc_b, sc_b = stats.skewnorm.fit(sim_b, a0, loc=loc0, scale=sc0)
            sim_b_ord = np.sort(sim_b)
            d_boot[b] = _estadistico_ks_1muestra(
                sim_b_ord, stats.skewnorm.cdf(sim_b_ord, a=a_b, loc=loc_b, scale=sc_b)
            )
    else:
        raise ValueError("familia debe ser 'norm' o 'skewnorm'.")

    # Fórmula insesgada de Monte Carlo (Davison & Hinkley, 1997)
    p_boot = float((1 + np.sum(d_boot >= d_obs)) / (n_boot + 1))
    return float(d_obs), p_boot


def _evaluar_tabla_contraste_multinomial(
    votos: np.ndarray,
    x_ideol: np.ndarray,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Evalúa modelos nulo (k=0), espacial lineal (k=1), cuadrático (k=2) y saturado (k=q-1)."""
    q = len(votos)
    n_tot = float(np.sum(votos))
    p_emp = votos / n_tot
    p_unif = np.full(q, 1.0 / q)

    theta_lin, p_lin = _ajustar_canonico_espacial_q5(votos, x_ideol, grado=1)
    theta_quad, p_quad = _ajustar_canonico_espacial_q5(votos, x_ideol, grado=2)
    p_sat = p_emp.copy()

    ll_sat = float(np.sum(votos * np.log(np.clip(p_sat, 1e-15, 1.0))))

    modelos = [
        ("Nulo Uniforme (k=0)", 0, p_unif, "epsilon_a = 0"),
        ("Canónico Espacial Lineal (k=1)", 1, p_lin, f"theta_1={theta_lin[0]:.4f}"),
        (
            "Canónico Espacial Cuadrático (k=2)",
            2,
            p_quad,
            f"theta_1={theta_quad[0]:.4f}, theta_2={theta_quad[1]:.4f}",
        ),
        (
            f"Canónico Saturado / Referencia (k={q - 1})",
            q - 1,
            p_sat,
            "epsilon_a = -ln(p_emp,a / p_emp,0)",
        ),
    ]

    filas = []
    for nombre_m, k_m, p_m, desc_param in modelos:
        p_safe = np.clip(p_m, 1e-15, 1.0)
        ll_m = float(np.sum(votos * np.log(p_safe)))
        aic_m = 2.0 * k_m - 2.0 * ll_m
        bic_m = k_m * np.log(n_tot) - 2.0 * ll_m
        df_res = (q - 1) - k_m

        if df_res == 0:
            ll_m = ll_sat
            aic_m = 2.0 * k_m - 2.0 * ll_sat
            bic_m = k_m * np.log(n_tot) - 2.0 * ll_sat
            g2_dev = 0.0
            g2_pval = np.nan
            chi2_pearson = 0.0
            d_kl = 0.0
            cramer_v = 0.0
        else:
            g2_dev = float(2.0 * (ll_sat - ll_m))
            g2_pval = float(stats.chi2.sf(g2_dev, df=df_res))
            esperados = n_tot * p_safe
            chi2_pearson = float(np.sum((votos - esperados) ** 2 / esperados))
            d_kl = float(np.sum(p_emp * np.log(p_emp / p_safe)))
            cramer_v = float(np.sqrt(chi2_pearson / (n_tot * (q - 1))))

        filas.append({
            "Modelo": nombre_m,
            "Params_k": k_m,
            "Parametros_MLE": desc_param,
            "Log_Verosimilitud": ll_m,
            "AIC": aic_m,
            "BIC": bic_m,
            "Devianza_G2": g2_dev,
            "gl": df_res,
            "p_valor_G2": g2_pval,
            "Chi2_Pearson": chi2_pearson,
            "D_KL_nats": d_kl,
            "V_Cramer": cramer_v,
        })

    return pd.DataFrame(filas), p_emp, p_lin, p_quad


def calcular_ltr_y_contraste_29n(
    df_29n: pd.DataFrame | None = None,
    n_boot_ks: int = 500,
) -> dict:
    """
    1) Analiza la LTR municipal tau_c = ln(N_+/N_-) y contrasta Normal vs Skew-Normal (MLE + KS continuo).
    2) Contrasta modelos canónicos no saturados (k=0, 1, 2) frente al saturado (k=4) en q=5
       (corrigiendo votos_4 para contener únicamente FA 2026 = 1.434.767) y reporta además
       el diagnóstico sobre el subespacio ideológico q=4 sin categoría residual heterogénea.
    """
    meta_pdf = {}
    if df_29n is None or df_29n.empty:
        df_29n, meta_pdf = extraer_municipios_29n_pdf("es-ES.pdf", forzar_relectura=False)

    if not df_29n.empty and "tau_c" in df_29n.columns:
        tau = df_29n["tau_c"].dropna().to_numpy(dtype=float)
        fuente_ltr = "Municipal_es-ES.pdf"
    else:
        ruta_ccaa = _resolver_ruta("datos_elecciones_29n_2026.csv")
        if ruta_ccaa.exists():
            print("[AVISO] Usando respaldo agregado por CCAA (N=19) al no disponerse de es-ES.pdf.")
            df_ccaa = pd.read_csv(ruta_ccaa)
            p_plus = np.clip(
                df_ccaa["Participacion_2026_Pct"].to_numpy(dtype=float) / 100.0,
                1e-6,
                1.0 - 1e-6,
            )
            tau = np.log(p_plus / (1.0 - p_plus))
            fuente_ltr = "Respaldo_CCAA_N19"
        else:
            raise FileNotFoundError(
                "No se encontró ni 'es-ES.pdf' ni 'datos_elecciones_29n_2026.csv' para calcular la LTR."
            )

    n_ltr = len(tau)
    ltr_stats = {
        "fuente": fuente_ltr,
        "n_obs": int(n_ltr),
        "tau_media": float(np.mean(tau)),
        "tau_std": float(np.std(tau, ddof=1)),
        "tau_mediana": float(np.median(tau)),
        "tau_iqr": float(np.percentile(tau, 75) - np.percentile(tau, 25)),
        "tau_asimetria": float(stats.skew(tau, bias=False)),
        **meta_pdf,
    }

    # --- Ajuste MLE Normal vs Skew-Normal sobre la variable continua tau_c ---
    print(f"⏳ Calculando test KS con bootstrap paramétrico tipo Lilliefors ({n_boot_ks} réplicas)...")

    mu_norm, sd_norm = stats.norm.fit(tau)
    ll_norm = float(np.sum(stats.norm.logpdf(tau, loc=mu_norm, scale=sd_norm)))
    aic_norm = 2.0 * 2 - 2.0 * ll_norm
    bic_norm = 2 * np.log(n_ltr) - 2.0 * ll_norm
    d_ks_norm, p_ks_norm = _ks_bootstrap_parametrico(
        tau, "norm", (mu_norm, sd_norm), n_boot=n_boot_ks, seed=29112026
    )

    a_sn, loc_sn, scale_sn = stats.skewnorm.fit(tau)
    ll_sn = float(np.sum(stats.skewnorm.logpdf(tau, a=a_sn, loc=loc_sn, scale=scale_sn)))
    aic_sn = 2.0 * 3 - 2.0 * ll_sn
    bic_sn = 3 * np.log(n_ltr) - 2.0 * ll_sn
    d_ks_sn, p_ks_sn = _ks_bootstrap_parametrico(
        tau, "skewnorm", (a_sn, loc_sn, scale_sn), n_boot=n_boot_ks, seed=29112027
    )

    df_ltr_modelos = pd.DataFrame([
        {
            "Modelo_LTR": "Normal (mu, sigma)",
            "Params_k": 2,
            "Parametros_MLE": f"mu={mu_norm:.4f}, sigma={sd_norm:.4f}",
            "Log_Verosimilitud": ll_norm,
            "AIC": aic_norm,
            "BIC": bic_norm,
            "Delta_AIC": aic_norm - min(aic_norm, aic_sn),
            "KS_D_continuo": d_ks_norm,
            "KS_p_valor_boot": p_ks_norm,
        },
        {
            "Modelo_LTR": "Skew-Normal (alpha, xi, omega)",
            "Params_k": 3,
            "Parametros_MLE": f"alpha={a_sn:.4f}, xi={loc_sn:.4f}, omega={scale_sn:.4f}",
            "Log_Verosimilitud": ll_sn,
            "AIC": aic_sn,
            "BIC": bic_sn,
            "Delta_AIC": aic_sn - min(aic_norm, aic_sn),
            "KS_D_continuo": d_ks_sn,
            "KS_p_valor_boot": p_ks_sn,
        },
    ])

    # --- Contraste multinomial q=5 (29N): corregido (solo FA 2026 en el 4º bloque) ---
    votos_4 = np.array(
        [9_203_551, 8_168_941, 4_555_225, 1_434_767],
        dtype=float,
    )
    n_ref_q5, etiqueta_5, fuente_q5 = _obtener_totales_nacionales_q5(votos_4)
    votos_5 = n_ref_q5 - float(np.sum(votos_4))

    categorias_q5 = ["PP", "PSOE", "VOX", "FA", etiqueta_5]
    votos_q5 = np.append(votos_4, votos_5)
    assert np.isclose(np.sum(votos_q5), n_ref_q5, atol=1e-6), (
        f"Inconsistencia contable en votos_q5: {np.sum(votos_q5):.0f} != {n_ref_q5:.0f}"
    )
    print(f"📊 Contraste multinomial q=5 cerrado sobre '{fuente_q5}': N = {int(round(n_ref_q5)):,} ({etiqueta_5} = {int(round(votos_5)):,}).")

    x_ideol = np.array([0.45, -0.30, 0.85, -0.75, 0.00], dtype=float)
    df_contraste_q5, p_emp, p_lin, p_quad = _evaluar_tabla_contraste_multinomial(votos_q5, x_ideol)
    p_unif = np.full(len(votos_q5), 1.0 / len(votos_q5))

    # Contraste auxiliar en subespacio q=4 (excluye resto heterogéneo con x=0.00)
    df_contraste_q4_nucleo, _, _, _ = _evaluar_tabla_contraste_multinomial(votos_4, x_ideol[:4])

    return {
        "df_municipios": df_29n,
        "ltr_stats": ltr_stats,
        "tau_array": tau,
        "ltr_fit_params": {
            "norm": (mu_norm, sd_norm),
            "skewnorm": (a_sn, loc_sn, scale_sn),
        },
        "df_ltr_modelos": df_ltr_modelos,
        "categorias_q5": categorias_q5,
        "x_ideol": x_ideol,
        "votos_q5": votos_q5,
        "p_emp": p_emp,
        "p_unif": p_unif,
        "p_canon_lin": p_lin,
        "p_canon_quad": p_quad,
        "df_contraste_q5": df_contraste_q5,
        "df_contraste_q4_nucleo": df_contraste_q4_nucleo,
    }


# ==============================================================================
# BLOQUE 3: SECCIÓN 5.3 — INFERENCIA CANÓNICA EXACTA POTTS (q=3, N=9, 3^9=19.683)
# ==============================================================================
GRUPOS_9 = [
    "GEH Bildu",
    "GJxCAT",
    "GMx",
    "GP",
    "GR",
    "GS",
    "GSUMAR",
    "GV (EAJ-PNV)",
    "GVOX",
]

ZIPS_CONGRESO_53 = [
    "VOT_20260922205118.zip",
    "VOT_20260923145110.zip",
    "VOT_20260929202711.zip",
    "VOT_20260930153631.zip",
]

ESTADOS_POTTS_LABELS = ("No", "Abstención", "Sí")
MAPA_VOTO_POTTS = {
    "No": 0,
    "NO": 0,
    "En contra": 0,
    "Abstención": 1,
    "Abstencion": 1,
    "ABSTENCIÓN": 1,
    "Sí": 2,
    "Si": 2,
    "SÍ": 2,
    "A favor": 2,
}


def descubrir_zips_congreso(zips_por_defecto: list[str] = ZIPS_CONGRESO_53) -> list[Path]:
    """
    Detecta automáticamente todos los paquetes VOT_*.zip en BASE_DIR (o usa los
    indicados por defecto) para escalar la muestra M sin modificar el código.
    """
    encontrados = sorted(BASE_DIR.glob("VOT_*.zip"))
    if encontrados:
        return encontrados
    resueltos = []
    for z in zips_por_defecto:
        p = _resolver_ruta(z)
        if p.exists():
            resueltos.append(p)
    return resueltos


def cargar_microestados_congreso_potts(
    zip_paths: list[str] | list[Path] | None = None,
    grupos: list[str] = GRUPOS_9,
    max_json: int | None = None,
) -> tuple[np.ndarray, pd.DataFrame, dict]:
    """
    Lee los JSON de los ZIP del Congreso y devuelve:
      - estados_data: matriz (M, 9) con valores enteros en {0: No, 1: Abstención, 2: Sí}
      - df_meta: DataFrame con metadatos de cada votación (sesión, fecha, archivo)
      - resumen_carga: diccionario con proporciones empíricas de Sí/No/Abstención y rango temporal
    """
    if zip_paths is None:
        rutas_zip = descubrir_zips_congreso()
    else:
        rutas_zip = [_resolver_ruta(str(z)) for z in zip_paths if _resolver_ruta(str(z)).exists()]

    filas = []
    meta = []
    contador_json = 0

    for ruta_resuelta in rutas_zip:
        with zipfile.ZipFile(ruta_resuelta, "r") as zf:
            for nombre in sorted(zf.namelist()):
                if nombre.endswith("/") or not nombre.lower().endswith(".json"):
                    continue
                if max_json is not None and contador_json >= max_json:
                    break
                contador_json += 1
                raw = json.loads(zf.read(nombre).decode("utf-8"))
                votaciones = raw.get("votaciones", [])

                conteos = {g: [0, 0, 0] for g in grupos}
                for v in votaciones:
                    g = v.get("grupo")
                    voto_str = str(v.get("voto", "")).strip()
                    if g in conteos and voto_str in MAPA_VOTO_POTTS:
                        conteos[g][MAPA_VOTO_POTTS[voto_str]] += 1

                estado_vec = []
                for g in grupos:
                    c_no, c_abs, c_si = conteos[g]
                    if (c_no + c_abs + c_si) == 0:
                        estado_vec.append(1)
                    else:
                        max_c = max(c_no, c_abs, c_si)
                        if c_abs == max_c and (c_si == c_abs or c_no == c_abs):
                            estado_vec.append(1)
                        elif c_si == c_no and c_si == max_c:
                            estado_vec.append(1)
                        else:
                            estado_vec.append(int(np.argmax([c_no, c_abs, c_si])))

                filas.append(estado_vec)
                info = raw.get("informacion", {})
                meta.append({
                    "zip": ruta_resuelta.name,
                    "archivo": nombre,
                    "sesion": info.get("sesion"),
                    "numeroVotacion": info.get("numeroVotacion"),
                    "fecha": info.get("fecha"),
                })
        if max_json is not None and contador_json >= max_json:
            break

    if len(filas) == 0:
        raise RuntimeError("No se encontraron archivos JSON de votaciones en los ZIP indicados.")

    estados_data = np.asarray(filas, dtype=np.int8)
    df_meta = pd.DataFrame(meta)
    fechas_validas = df_meta["fecha"].dropna().astype(str).tolist()
    resumen_carga = {
        "n_zips": len(rutas_zip),
        "n_votaciones": int(estados_data.shape[0]),
        "fecha_min": min(fechas_validas) if fechas_validas else "N/D",
        "fecha_max": max(fechas_validas) if fechas_validas else "N/D",
        "pct_no": float(100.0 * np.mean(estados_data == 0)),
        "pct_abstencion": float(100.0 * np.mean(estados_data == 1)),
        "pct_si": float(100.0 * np.mean(estados_data == 2)),
    }
    return estados_data, df_meta, resumen_carga


def _construir_espacio_potts(n_nodes: int = 9, q: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Precalcula los q^N = 19.683 microestados y las matrices indicadoras para evaluar
    Z, marginales y coincidencias de pares de forma exacta en < 1 ms por iteración.
    """
    n_states = q ** n_nodes
    idx = np.arange(n_states, dtype=np.int32)[:, None]
    powers = (q ** np.arange(n_nodes - 1, -1, -1, dtype=np.int32))[None, :]
    states = ((idx // powers) % q).astype(np.int8)

    iu, ju = np.triu_indices(n_nodes, k=1)
    onehot = np.zeros((n_states, n_nodes * q), dtype=np.float64)
    for i in range(n_nodes):
        for c in range(q):
            onehot[:, i * q + c] = (states[:, i] == c)

    pair_eq = (states[:, iu] == states[:, ju]).astype(np.float64)
    return onehot, pair_eq, iu, ju


def _soft_threshold(x: np.ndarray, thresh: float) -> np.ndarray:
    return np.sign(x) * np.maximum(np.abs(x) - thresh, 0.0)


def _entropia_independiente_exacta(f_mat: np.ndarray) -> float:
    """
    Calcula la entropía adimensional exacta S_ind / k_B = -sum_{i,c} f_{i,c} ln(f_{i,c})
    evaluando únicamente el soporte estrictamente positivo (0 ln 0 = 0), sin sesgo por recorte.
    """
    pos = f_mat[f_mat > 0.0]
    return float(-np.sum(pos * np.log(pos)))


def _ajustar_potts_fista(
    f_emp: np.ndarray,
    c_emp: np.ndarray,
    onehot: np.ndarray,
    pair_eq: np.ndarray,
    n_nodes: int = 9,
    q: int = 3,
    l1_reg: float = 0.025,
    l2_reg: float = 1e-3,
    lr: float = 0.45,
    n_iter: int = 600,
    h_init: np.ndarray | None = None,
    J_init: np.ndarray | None = None,
    tol: float = 1e-7,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Maximiza la log-verosimilitud penalizada (L1 sobre J_ij + ridge L2) mediante
    gradiente proximal acelerado (FISTA) con reinicio adaptativo de gradiente,
    criterio de parada KKT y gauge suma cero en los campos locales h_{i,c}.
    """
    h = np.zeros(n_nodes * q, dtype=np.float64) if h_init is None else h_init.copy()
    J = np.zeros(pair_eq.shape[1], dtype=np.float64) if J_init is None else J_init.copy()
    y_h = h.copy()
    y_J = J.copy()
    t_nesterov = 1.0

    for _ in range(n_iter):
        neg_E = onehot @ y_h + pair_eq @ y_J
        m = np.max(neg_E)
        lnZ = m + np.log(np.sum(np.exp(neg_E - m)))
        probs = np.exp(neg_E - lnZ)
        f_mod = probs @ onehot
        c_mod = probs @ pair_eq

        grad_h = (f_emp - f_mod) - l2_reg * y_h
        grad_J = (c_emp - c_mod) - l2_reg * y_J

        h_next = (y_h + lr * grad_h).reshape(n_nodes, q)
        h_next -= np.mean(h_next, axis=1, keepdims=True)
        h_next = h_next.ravel()

        J_next = _soft_threshold(y_J + lr * grad_J, lr * l1_reg)

        res_kkt = max(
            float(np.max(np.abs(h_next - y_h))) / lr,
            float(np.max(np.abs(J_next - y_J))) / lr,
        )
        if res_kkt < tol:
            h, J = h_next, J_next
            break

        criterio_reinicio = float(
            np.sum((y_h - h_next) * (h_next - h)) + np.sum((y_J - J_next) * (J_next - J))
        )
        if criterio_reinicio > 0.0:
            t_nesterov = 1.0
            y_h = h_next.copy()
            y_J = J_next.copy()
        else:
            t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_nesterov ** 2))
            mom = (t_nesterov - 1.0) / t_next
            y_h = h_next + mom * (h_next - h)
            y_J = J_next + mom * (J_next - J)
            t_nesterov = t_next

        h, J = h_next, J_next

    neg_E = onehot @ h + pair_eq @ J
    m = np.max(neg_E)
    lnZ = float(m + np.log(np.sum(np.exp(neg_E - m))))
    probs = np.exp(neg_E - lnZ)
    f_mod = probs @ onehot
    c_mod = probs @ pair_eq
    s_nats = float(lnZ - np.sum(probs * neg_E))
    return h, J, f_mod, c_mod, s_nats


def ajustar_modelo_inverso_congreso(
    estados_data: np.ndarray,
    grupos: list[str] = GRUPOS_9,
    l1_reg: float = 0.025,
    l2_reg: float = 1e-3,
    n_iter: int = 600,
    n_bootstrap: int = 300,
    seed: int = 29112026,
    tol: float = 1e-7,
) -> dict:
    """
    Resuelve el problema inverso exacto de Kronecker-Potts (q=3, 3^9=19.683 estados)
    con regularización dispersa L1 y bootstrap no paramétrico para intervalos de confianza,
    descomponiendo la coincidencia empírica por estado (No / Abstención / Sí).
    """
    n_muestras, n_grupos = estados_data.shape
    q = 3
    onehot, pair_eq, iu, ju = _construir_espacio_potts(n_grupos, q)

    f_emp = np.zeros((n_grupos, q), dtype=np.float64)
    for c in range(q):
        f_emp[:, c] = np.mean(estados_data == c, axis=0)
    f_emp_flat = f_emp.ravel()

    # Coincidencia empírica total y desglosada por estado {0: No, 1: Abstención, 2: Sí}
    c_emp_no = np.mean((estados_data[:, iu] == 0) & (estados_data[:, ju] == 0), axis=0)
    c_emp_abs = np.mean((estados_data[:, iu] == 1) & (estados_data[:, ju] == 1), axis=0)
    c_emp_si = np.mean((estados_data[:, iu] == 2) & (estados_data[:, ju] == 2), axis=0)
    c_emp = c_emp_no + c_emp_abs + c_emp_si

    modos_dom = []
    for cn, ca, cs in zip(c_emp_no, c_emp_abs, c_emp_si):
        idx_max = int(np.argmax([cn, ca, cs]))
        modos_dom.append(ESTADOS_POTTS_LABELS[idx_max] if max(cn, ca, cs) > 0 else "N/D")

    # 1) Modelo independiente (J_ij = 0): entropía exacta sobre soporte positivo
    s_ind = _entropia_independiente_exacta(f_emp)

    # 2) Modelo interactivo de Potts (q=3) con regularización L1
    h_hat, J_triu, f_mod_flat, c_mod, s_int = _ajustar_potts_fista(
        f_emp_flat,
        c_emp,
        onehot,
        pair_eq,
        n_nodes=n_grupos,
        q=q,
        l1_reg=l1_reg,
        l2_reg=l2_reg,
        n_iter=n_iter,
        tol=tol,
    )
    h_mat = h_hat.reshape(n_grupos, q)
    f_mod = f_mod_flat.reshape(n_grupos, q)

    J_mat = np.zeros((n_grupos, n_grupos), dtype=np.float64)
    J_mat[iu, ju] = J_triu
    J_mat[ju, iu] = J_triu

    reduccion_pct = 100.0 * (s_ind - s_int) / s_ind if s_ind != 0 else np.nan

    # 3) Bootstrap no paramétrico (remuestreo de votaciones con reemplazo)
    rng = np.random.default_rng(seed)
    J_boot = np.zeros((n_bootstrap, len(iu)), dtype=np.float64)
    s_ind_boot = np.zeros(n_bootstrap, dtype=np.float64)
    s_int_boot = np.zeros(n_bootstrap, dtype=np.float64)
    red_boot = np.zeros(n_bootstrap, dtype=np.float64)

    print(f"⏳ Ejecutando bootstrap no paramétrico ({n_bootstrap} réplicas) en espacio exacto 3^9=19.683...")
    for b in range(n_bootstrap):
        idx_b = rng.integers(0, n_muestras, size=n_muestras)
        muestra_b = estados_data[idx_b]

        f_b = np.zeros((n_grupos, q), dtype=np.float64)
        for c in range(q):
            f_b[:, c] = np.mean(muestra_b == c, axis=0)
        c_b = np.mean(muestra_b[:, iu] == muestra_b[:, ju], axis=0)

        s_ind_b = _entropia_independiente_exacta(f_b)

        _, J_b, _, _, s_int_b = _ajustar_potts_fista(
            f_b.ravel(),
            c_b,
            onehot,
            pair_eq,
            n_nodes=n_grupos,
            q=q,
            l1_reg=l1_reg,
            l2_reg=l2_reg,
            n_iter=n_iter,
            h_init=h_hat,
            J_init=J_triu,
            tol=tol,
        )
        J_boot[b] = J_b
        s_ind_boot[b] = s_ind_b
        s_int_boot[b] = s_int_b
        red_boot[b] = 100.0 * (s_ind_b - s_int_b) / s_ind_b

    J_std = np.std(J_boot, axis=0, ddof=1)
    J_ci_low = np.percentile(J_boot, 2.5, axis=0)
    J_ci_high = np.percentile(J_boot, 97.5, axis=0)
    prob_no_cero = np.mean(np.abs(J_boot) > 1e-6, axis=0)
    ic95_excluye_cero = (J_ci_low > 0.0) | (J_ci_high < 0.0)
    c_ind = np.sum(f_emp[iu] * f_emp[ju], axis=1)

    sig_mat = np.zeros((n_grupos, n_grupos), dtype=bool)
    sig_mat[iu, ju] = ic95_excluye_cero
    sig_mat[ju, iu] = ic95_excluye_cero

    df_acoplamientos = pd.DataFrame({
        "Grupo_i": [grupos[i] for i in iu],
        "Grupo_j": [grupos[j] for j in ju],
        "J_ij": J_triu,
        "J_ij_std_boot": J_std,
        "IC95_inf": J_ci_low,
        "IC95_sup": J_ci_high,
        "Prob_no_cero_boot": prob_no_cero,
        "IC95_excluye_cero": ic95_excluye_cero,
        "Coinc_emp": c_emp,
        "Coinc_No": c_emp_no,
        "Coinc_Abs": c_emp_abs,
        "Coinc_Si": c_emp_si,
        "Modo_coinc_dom": modos_dom,
        "Coinc_ind": c_ind,
        "Coinc_mod": c_mod,
    })
    df_acoplamientos = (
        df_acoplamientos.assign(_abs_J=np.abs(df_acoplamientos["J_ij"]))
        .sort_values(["_abs_J", "J_ij"], ascending=[False, False])
        .drop(columns=["_abs_J"])
        .reset_index(drop=True)
    )

    df_campos = pd.DataFrame({
        "Grupo": grupos,
        "h_No": h_mat[:, 0],
        "h_Abstencion": h_mat[:, 1],
        "h_Si": h_mat[:, 2],
        "P_emp_No": f_emp[:, 0],
        "P_emp_Abs": f_emp[:, 1],
        "P_emp_Si": f_emp[:, 2],
        "P_mod_No": f_mod[:, 0],
        "P_mod_Abs": f_mod[:, 1],
        "P_mod_Si": f_mod[:, 2],
    })

    return {
        "n_votaciones": int(n_muestras),
        "n_parametros": int(n_grupos * (q - 1) + len(iu)),
        "l1_reg": float(l1_reg),
        "S_ind_over_kB": float(s_ind),
        "S_ind_std_boot": float(np.std(s_ind_boot, ddof=1)),
        "S_int_over_kB": float(s_int),
        "S_int_std_boot": float(np.std(s_int_boot, ddof=1)),
        "reduccion_entropica_pct": float(reduccion_pct),
        "reduccion_std_boot": float(np.std(red_boot, ddof=1)),
        "reduccion_ic95": (float(np.percentile(red_boot, 2.5)), float(np.percentile(red_boot, 97.5))),
        "h_mat": h_mat,
        "J_mat": J_mat,
        "sig_mat": sig_mat,
        "df_campos": df_campos,
        "df_acoplamientos": df_acoplamientos,
    }


def exportar_anexo_c_y_figuras(
    res_52_term: dict,
    res_52_29n: dict,
    res_53: dict,
    out_dir: str = "anexo_c_figuras",
) -> None:
    """Genera todas las tablas del Anexo C (.csv y .tex) y las figuras 5.2 y 5.3."""
    os.makedirs(out_dir, exist_ok=True)

    df_esc = res_52_term["df_escalado"]
    df_ltr_mod = res_52_29n["df_ltr_modelos"]
    df_con_q5 = res_52_29n["df_contraste_q5"]
    df_con_q4 = res_52_29n["df_contraste_q4_nucleo"]
    df_cam = res_53["df_campos"]
    df_aco = res_53["df_acoplamientos"]

    df_esc.to_csv(os.path.join(out_dir, "tabla_C1_escalado_q5.csv"), index=False)
    df_ltr_mod.to_csv(os.path.join(out_dir, "tabla_C2a_ltr_modelos_29n.csv"), index=False)
    df_con_q5.to_csv(os.path.join(out_dir, "tabla_C2b_contraste_q5_29n.csv"), index=False)
    df_con_q4.to_csv(os.path.join(out_dir, "tabla_C2c_contraste_q4_nucleo_29n.csv"), index=False)
    df_cam.to_csv(os.path.join(out_dir, "tabla_C3_campos_potts_congreso.csv"), index=False)
    df_aco.to_csv(os.path.join(out_dir, "tabla_C4_acoplamientos_potts_congreso.csv"), index=False)

    def _df_a_latex_seguro(df_in: pd.DataFrame, caption: str, label: str) -> str:
        df_fmt = df_in.copy()
        df_fmt.columns = [str(c).replace("_", " ") for c in df_fmt.columns]
        return df_fmt.to_latex(index=False, float_format="%.4f", caption=caption, label=label, escape=True)

    cols_c4_tex = [
        "Grupo_i", "Grupo_j", "J_ij", "IC95_inf", "IC95_sup",
        "Prob_no_cero_boot", "Coinc_emp", "Coinc_No", "Coinc_Si", "Coinc_ind",
    ]

    with open(os.path.join(out_dir, "tablas_anexo_c.tex"), "w", encoding="utf-8") as f:
        f.write("% Tablas generadas automáticamente para el Anexo C (requiere \\usepackage{booktabs})\n")
        f.write(_df_a_latex_seguro(df_esc, "Escalado canónico $q=5$ (analítico vs. Monte Carlo)", "tab:C1") + "\n")
        f.write(_df_a_latex_seguro(df_ltr_mod, "Ajuste MLE y test KS (bootstrap Lilliefors) de la LTR municipal (29N)", "tab:C2a") + "\n")
        f.write(_df_a_latex_seguro(df_con_q5, "Contraste multinomial canónico $q=5$ en 29N (FA 2026 depurado)", "tab:C2b") + "\n")
        f.write(_df_a_latex_seguro(
            df_cam[["Grupo", "h_No", "h_Abstencion", "h_Si", "P_emp_No", "P_emp_Abs", "P_emp_Si"]],
            "Campos locales $h_{i,c}$ (Potts $q=3$) en el Congreso",
            "tab:C3",
        ) + "\n")
        f.write(_df_a_latex_seguro(
            df_aco[cols_c4_tex].head(15),
            "Principales acoplamientos $J_{ij}$ con bootstrap $L_1$ y desglose de coincidencia (Potts $q=3$)",
            "tab:C4",
        ))

    # --- Figura 5.2: Fluctuaciones (Analítica vs MC) y LTR municipal con ajustes MLE ---
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    ns = df_esc["N"].to_numpy(dtype=float)
    fluc_ana = df_esc["Fluc_relativa_analitica"].to_numpy(dtype=float)
    fluc_mc = df_esc["Fluc_relativa_MC"].to_numpy(dtype=float)

    axes[0].loglog(ns, fluc_ana, "-", linewidth=1.8, label=r"Curva analítica exacta ($q=5$)")
    axes[0].loglog(
        ns,
        fluc_mc,
        "o",
        markersize=7,
        label=f"Simulación Monte Carlo ({res_52_term['n_replicas_mc']} réplicas)",
    )
    axes[0].loglog(ns, fluc_ana[0] * (ns / ns[0]) ** (-0.5), "--", alpha=0.8, label=r"Escala teórica $N^{-1/2}$")
    axes[0].set_xlabel("Tamaño del sistema $N$")
    axes[0].set_ylabel(r"Fluctuación relativa $\Delta^* H / |\langle H \rangle|$")
    axes[0].set_title("Decaimiento de fluctuaciones canónicas")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(True, which="both", alpha=0.3)

    tau = res_52_29n["tau_array"]
    n_bins = min(60, max(12, int(np.sqrt(len(tau)))))
    axes[1].hist(
        tau,
        bins=n_bins,
        density=True,
        alpha=0.45,
        color="steelblue",
        edgecolor="black",
        label=f"Municipios 29N (N={len(tau)})",
    )

    x_grid = np.linspace(np.min(tau) - 0.15, np.max(tau) + 0.15, 400)
    mu_n, sd_n = res_52_29n["ltr_fit_params"]["norm"]
    a_sn, loc_sn, sc_sn = res_52_29n["ltr_fit_params"]["skewnorm"]
    axes[1].plot(x_grid, stats.norm.pdf(x_grid, mu_n, sd_n), "--", linewidth=1.8, label="Ajuste Normal (MLE)")
    axes[1].plot(x_grid, stats.skewnorm.pdf(x_grid, a_sn, loc_sn, sc_sn), "-", linewidth=2.0, label="Ajuste Skew-Normal (MLE)")
    axes[1].axvline(np.mean(tau), color="dimgray", linestyle=":", label=f"Media = {np.mean(tau):.4f}")
    axes[1].set_xlabel(r"Tasa logarítmica de participación $\tau_c = \ln(N_{+,c}/N_{-,c})$")
    axes[1].set_ylabel("Densidad de probabilidad")
    axes[1].set_title("Distribución LTR municipal (29N)")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_5_2_canonico_29n.png"), dpi=300)
    plt.close(fig)

    # --- Figura 5.3: Matriz de acoplamientos J_ij (escala simétrica) y entropía Potts q=3 ---
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))
    J_mat = res_53["J_mat"]
    sig_mat = res_53["sig_mat"]
    max_abs = float(np.max(np.abs(J_mat)))
    max_abs = max(max_abs, 0.1)

    im = axes[0].imshow(J_mat, cmap="coolwarm", vmin=-max_abs, vmax=max_abs, aspect="auto")
    ticks = np.arange(len(GRUPOS_9))
    axes[0].set_xticks(ticks)
    axes[0].set_xticklabels(GRUPOS_9, rotation=45, ha="right", fontsize=8)
    axes[0].set_yticks(ticks)
    axes[0].set_yticklabels(GRUPOS_9, fontsize=8)

    # Marcar con '*' los pares cuyo IC95% bootstrap excluye 0 bajo regularización L1
    for i in range(len(GRUPOS_9)):
        for j in range(len(GRUPOS_9)):
            if i != j and sig_mat[i, j]:
                axes[0].text(j, i, "*", ha="center", va="center", color="black", fontsize=11, fontweight="bold")

    axes[0].set_title(r"Acoplamientos Potts ($q=3$, $L_1$) $J_{ij}$ (* IC95% $\neq 0$)")
    cbar = fig.colorbar(im, ax=axes[0], shrink=0.85)
    cbar.set_label(r"$J_{ij}$ (blanco = $0$, independencia)", fontsize=8.5)

    entropias = [res_53["S_ind_over_kB"], res_53["S_int_over_kB"]]
    errores = [res_53["S_ind_std_boot"], res_53["S_int_std_boot"]]
    etiquetas_bar = ["Independiente ($J_{ij}=0$)", "Interactivo ($J_{ij}\\neq 0$)"]
    barras = axes[1].bar(
        etiquetas_bar,
        entropias,
        yerr=errores,
        capsize=6,
        color=["#7f8c8d", "#2980b9"],
        edgecolor="black",
        alpha=0.88,
    )
    axes[1].set_ylim(0, max(entropias) * 1.22)
    axes[1].set_ylabel(r"Entropía $S/k_B$ (nats)")
    axes[1].set_title(
        f"Reducción entrópica: {res_53['reduccion_entropica_pct']:.2f}% ± {res_53['reduccion_std_boot']:.2f}%"
    )
    axes[1].grid(True, axis="y", alpha=0.3)

    for bar, val, err in zip(barras, entropias, errores):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2.0,
            val + err + 0.18,
            f"{val:.2f} ± {err:.2f} nats",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_5_3_congreso_potts_inverso.png"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    res_52_term = verificar_termodinamica_q5()
    res_52_29n = calcular_ltr_y_contraste_29n(globals().get("df_29n"))

    estados_cong, _, meta_cong = cargar_microestados_congreso_potts()
    res_53 = ajustar_modelo_inverso_congreso(estados_cong, GRUPOS_9, l1_reg=0.025, n_bootstrap=300)

    exportar_anexo_c_y_figuras(res_52_term, res_52_29n, res_53)

    print("\n=== RESUMEN SECCIÓN 5.2 ===")
    print(f"<H> directo: {res_52_term['H_medio_1_directo']:.10f} | -d(lnZ)/dbeta: {res_52_term['H_medio_1_deriv_centrada']:.10f}")
    print(f"S/k_B (q=1): {res_52_term['S_over_kB_1']:.6f}")
    print(res_52_term["df_escalado"].to_string(index=False))

    print("\nLTR 29N:", res_52_29n["ltr_stats"])
    print(res_52_29n["df_ltr_modelos"].to_string(index=False))

    print("\nContraste multinomial q=5 (29N, FA 2026 depurado):")
    print(res_52_29n["df_contraste_q5"].to_string(index=False))

    print("\nDiagnóstico auxiliar en subespacio ideológico q=4 (PP, PSOE, VOX, FA sin resto heterogéneo x=0):")
    print(res_52_29n["df_contraste_q4_nucleo"].to_string(index=False))

    print("\n=== RESUMEN SECCIÓN 5.3 (MODELO DE POTTS q=3) ===")
    print(
        f"Paquetes ZIP: {meta_cong['n_zips']} | Votaciones: {meta_cong['n_votaciones']} "
        f"({meta_cong['fecha_min']} a {meta_cong['fecha_max']})"
    )
    print(
        f"Distribución empírica de posiciones de grupo -> Sí: {meta_cong['pct_si']:.1f}% | "
        f"No: {meta_cong['pct_no']:.1f}% | Abstención: {meta_cong['pct_abstencion']:.1f}%"
    )
    print(
        f"S_ind/k_B = {res_53['S_ind_over_kB']:.4f} ± {res_53['S_ind_std_boot']:.4f} nats | "
        f"S_int/k_B = {res_53['S_int_over_kB']:.4f} ± {res_53['S_int_std_boot']:.4f} nats | "
        f"Reducción = {res_53['reduccion_entropica_pct']:.2f}% ± {res_53['reduccion_std_boot']:.2f}% "
        f"(IC95%: [{res_53['reduccion_ic95'][0]:.2f}%, {res_53['reduccion_ic95'][1]:.2f}%])"
    )
    print("\nCampos locales h_{i,c} (Potts q=3):")
    print(res_53["df_campos"][["Grupo", "h_No", "h_Abstencion", "h_Si", "P_emp_No", "P_emp_Abs", "P_emp_Si"]].to_string(index=False))

    print("\nTop 10 acoplamientos J_ij (Potts q=3 con regularización L1, bootstrap y desglose por estado):")
    print(res_53["df_acoplamientos"].head(10).to_string(index=False))