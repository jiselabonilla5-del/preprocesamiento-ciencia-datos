"""Módulo para preprocesamiento de datasets."""

from typing import List, Optional

import pandas as pd


def cargar_dataset(ruta: str, sep: str = ',', encoding: str = 'utf-8') -> pd.DataFrame:
    """Carga un dataset desde un archivo CSV en un DataFrame de pandas."""
    return pd.read_csv(ruta, sep=sep, encoding=encoding)


def eliminar_columnas(df: pd.DataFrame, columnas: List[str]) -> pd.DataFrame:
    """Elimina columnas especificadas del DataFrame."""
    return df.drop(columns=[col for col in columnas if col in df.columns])


def reemplazar_valores_nulos(df: pd.DataFrame, estrategia: str = 'mediana', valor: Optional[float] = None) -> pd.DataFrame:
    """Reemplaza valores nulos en columnas numéricas según la estrategia especificada."""
    df = df.copy()
    columnas_numericas = df.select_dtypes(include=['number']).columns
    for col in columnas_numericas:
        if estrategia == 'media':
            relleno = df[col].mean()
        elif estrategia == 'mediana':
            relleno = df[col].median()
        elif estrategia == 'constante':
            if valor is None:
                raise ValueError('Se debe proporcionar un valor constante para estrategia="constante".')
            relleno = valor
        else:
            raise ValueError('Estrategia inválida. Use "media", "mediana" o "constante".')
        df[col] = df[col].fillna(relleno)
    return df


def normalizar_columnas(df: pd.DataFrame, columnas: Optional[List[str]] = None) -> pd.DataFrame:
    """Normaliza columnas numéricas mediante min-max scaling."""
    df = df.copy()
    if columnas is None:
        columnas = df.select_dtypes(include=['number']).columns.tolist()
    for col in columnas:
        if col not in df.columns:
            continue
        min_val = df[col].min()
        max_val = df[col].max()
        if max_val - min_val == 0:
            df[col] = 0.0
        else:
            df[col] = (df[col] - min_val) / (max_val - min_val)
    return df


def codificar_categoricas(df: pd.DataFrame, columnas: Optional[List[str]] = None) -> pd.DataFrame:
    """Codifica variables categóricas usando one-hot encoding."""
    if columnas is None:
        columnas = df.select_dtypes(include=['object', 'category']).columns.tolist()
    return pd.get_dummies(df, columns=columnas, drop_first=True)


def preprocesar_dataset(ruta: str, columnas_eliminar: Optional[List[str]] = None, estrategia_nulos: str = 'mediana', columnas_norm: Optional[List[str]] = None, columnas_cat: Optional[List[str]] = None) -> pd.DataFrame:
    """Ejecuta el flujo completo de preprocesamiento para un dataset CSV."""
    df = cargar_dataset(ruta)
    if columnas_eliminar:
        df = eliminar_columnas(df, columnas_eliminar)
    df = reemplazar_valores_nulos(df, estrategia=estrategia_nulos)
    df = normalizar_columnas(df, columnas=columnas_norm)
    df = codificar_categoricas(df, columnas=columnas_cat)
    return df


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Preprocesamiento de un archivo CSV.')
    parser.add_argument('ruta', help='Ruta al archivo CSV de entrada.')
    parser.add_argument('--eliminar', nargs='*', default=[], help='Columnas a eliminar.')
    parser.add_argument('--estrategia', choices=['media', 'mediana', 'constante'], default='mediana', help='Estrategia para valores nulos.')
    parser.add_argument('--constante', type=float, default=None, help='Valor constante para rellenar nulos.')
    args = parser.parse_args()

    df_preprocesado = preprocesar_dataset(
        ruta=args.ruta,
        columnas_eliminar=args.eliminar,
        estrategia_nulos=args.estrategia,
        columnas_norm=None,
        columnas_cat=None,
    )
    print('Dataset preprocesado con éxito. Filas:', len(df_preprocesado))
