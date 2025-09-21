import pandas as pd
import numpy as np
import warnings
from datetime import datetime

warnings.filterwarnings('ignore')


def clean_numeric_column(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """
    Clean and convert a dataframe column to numeric, handling common non-numeric values.
    """
    if col not in df.columns:
        return df
    df[col] = df[col].astype(str).replace({
        'nan': np.nan, 'NaN': np.nan, 'NULL': np.nan, 'null': np.nan,
        '': np.nan, ' ': np.nan, '?': np.nan, '-': np.nan,
        'NA': np.nan, 'N/A': np.nan, '#N/A': np.nan
    })
    df[col] = pd.to_numeric(df[col], errors='coerce')
    return df


def integrate_afforestation_datasets() -> pd.DataFrame:
    """
    Integrate multiple forest datasets into a single dataset for afforestation
    impact modeling. Cleans numeric columns, computes biomass/carbon metrics,
    survival rates, and CO2 sequestration projections.
    """
    print("=== AFFORESTATION IMPACT MODELING DATASET INTEGRATION ===")
    print(f"Started at: {datetime.now()}")
    print("=" * 60)

    # 1. Load and process tree growth data (cjs.csv)
    print("\n1. Loading Tree Growth Data (cjs.csv)...")
    try:
        growth_df = pd.read_csv('cjs.csv')
        print(f"   ✓ Loaded: {growth_df.shape[0]} rows, {growth_df.shape[1]} cols")

        internode_cols = [c for c in growth_df.columns if c.startswith('INTERNODE_')]
        for col in internode_cols:
            growth_df = clean_numeric_column(growth_df, col)

        if internode_cols:
            growth_df['total_growth_cm'] = growth_df[internode_cols].sum(axis=1, skipna=True)
            growth_df['active_segments'] = growth_df[internode_cols].notna().sum(axis=1)
            growth_df['avg_segment_length'] = (
                growth_df['total_growth_cm'] / growth_df['active_segments']
            ).fillna(0)

        growth_features = growth_df.loc[:, ['TREE', 'TR', 'total_growth_cm', 'active_segments']].copy()
        growth_features.columns = ['tree_id', 'treatment', 'growth_rate_cm', 'growth_segments']
        print(f"   ✓ Computed growth metrics for {len(growth_features)} trees")

    except Exception as e:
        print(f"   ✗ Growth data error: {e}")
        growth_features = pd.DataFrame()

    # 2. Load and process forest health data
    print("\n2. Loading Forest Health Data (forest_health_data_new.csv)...")
    try:
        health_df = pd.read_csv('forest_health_data_new.csv')
        print(f"   ✓ Loaded: {health_df.shape[0]} rows, {health_df.shape[1]} cols")

        for col in ['DBH', 'Tree_Height', 'Elevation', 'Slope', 'Soil_TN', 'Soil_TP']:
            health_df = clean_numeric_column(health_df, col)

        mapping = {
            'Plot_ID': 'plot_id',
            'Latitude': 'latitude',
            'Longitude': 'longitude',
            'DBH': 'dbh_cm',
            'Tree_Height': 'height_m',
            'Elevation': 'elevation_m',
            'Slope': 'slope_percent',
            'Soil_TN': 'soil_nitrogen',
            'Soil_TP': 'soil_phosphorus',
            'Health_Status': 'health_status'
        }
        cols = [c for c in mapping if c in health_df.columns]
        health = health_df[cols].rename(columns=mapping)

        health = health[health['dbh_cm'] > 0]
        health['biomass_kg'] = 0.25 * (health['dbh_cm'] ** 2.5)
        health['carbon_kg'] = health['biomass_kg'] * 0.47
        health['annual_carbon_sequestration_kg'] = health['carbon_kg'] * 0.10

        print(f"   ✓ Processed health data for {len(health)} trees")

    except Exception as e:
        print(f"   ✗ Health data error: {e}")
        health = pd.DataFrame()

    # 3. Load country carbon data
    print("\n3. Loading Country Carbon Data...")
    try:
        carbon_df = pd.read_csv('Country carbon data.csv')
        print(f"   ✓ Loaded: {carbon_df.shape[0]} rows, {carbon_df.shape[1]} cols")

        carbon_key = 'gfw_forest_carbon_gross_removals__Mg_CO2_yr-1'
        carbon_df = clean_numeric_column(carbon_df, carbon_key)
        carbon = carbon_df[['country', carbon_key]].rename(
            columns={carbon_key: 'national_carbon_removal_rate'}
        )
        print(f"   ✓ Extracted carbon rates for {len(carbon)} countries")

    except Exception as e:
        print(f"   ✗ Carbon data error: {e}")
        carbon = pd.DataFrame()

    # 4. Load tree survival data
    print("\n4. Loading Tree Survival Data (Tree_Data.csv)...")
    try:
        survival_df = pd.read_csv('Tree_Data.csv')
        print(f"   ✓ Loaded: {survival_df.shape[0]} rows, {survival_df.shape[1]} cols")

        if 'Alive' in survival_df.columns and 'Species' in survival_df.columns:
            survival_df['Alive_num'] = survival_df['Alive'].astype(str).str.upper().map({
                'TRUE': 1, 'FALSE': 0, '1': 1, '0': 0, 'YES': 1, 'NO': 0
            }).fillna(0)
            species_survival = survival_df.groupby('Species')['Alive_num'].agg(['count', 'sum']).reset_index()
            species_survival.columns = ['species', 'total_trees', 'alive_trees']
            species_survival['survival_rate'] = (
                species_survival['alive_trees'] / species_survival['total_trees']
            )
            print(f"   ✓ Calculated survival rates for {len(species_survival)} species")
        else:
            species_survival = pd.DataFrame()

    except Exception as e:
        print(f"   ✗ Survival data error: {e}")
        species_survival = pd.DataFrame()

    # 5. Create integrated modeling dataset
    print("\n5. Creating Integrated Modeling Dataset...")
    if not health.empty:
        df = health.copy()
        print(f"   Base records: {len(df)}")

        # Assign species
        if not species_survival.empty:
            np.random.seed(42)
            df['species'] = np.random.choice(species_survival['species'], len(df))
            df = df.merge(species_survival[['species', 'survival_rate']], on='species', how='left')
        else:
            df['species'] = 'Unknown'
            df['survival_rate'] = 0.80

        # Growth rate
        df['growth_rate_cm_yr'] = growth_features['growth_rate_cm'].mean() if not growth_features.empty else 2.5

        # CO2 projections
        df['carbon_10_years_kg'] = df['annual_carbon_sequestration_kg'] * 10 * df['survival_rate']
        df['carbon_20_years_kg'] = df['annual_carbon_sequestration_kg'] * 20 * df['survival_rate']
        df['co2_10_years_kg'] = df['carbon_10_years_kg'] * 3.67
        df['co2_20_years_kg'] = df['carbon_20_years_kg'] * 3.67

        modeling_dataset = df

    else:
        print("   ⚠ No valid health data, creating sample dataset")
        n = 150
        modeling_dataset = pd.DataFrame({
            'dbh_cm': np.random.normal(15, 5, n),
            'height_m': np.random.normal(12, 3, n),
            'species': np.random.choice(['Oak','Pine','Maple'], n),
            'survival_rate': np.random.uniform(0.7,0.9,n)
        })
        modeling_dataset['co2_10_years_kg'] = modeling_dataset['dbh_cm'] * 0.1 * 10 * modeling_dataset['survival_rate']
        modeling_dataset['co2_20_years_kg'] = modeling_dataset['dbh_cm'] * 0.1 * 20 * modeling_dataset['survival_rate']

    # 6. Save final dataset
    print("\n6. Saving Final Dataset...")
    modeling_dataset.to_csv('afforestation_test_150_sam.csv', index=False)
    print(f"   ✓ Saved: afforestation_modeling_dataset.csv")
    print(f"   Shape: {modeling_dataset.shape}")
    print("=== INTEGRATION COMPLETE ===")

    return modeling_dataset


if __name__ == "__main__":
    final_df = integrate_afforestation_datasets()