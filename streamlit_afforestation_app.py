# Advanced Afforestation Impact Calculator - Enhanced Streamlit Version
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
import math
import random
from datetime import datetime, timedelta
import io

warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="🌳 Advanced Afforestation Impact Calculator",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Application Data
@st.cache_data
def load_application_data():
    return {
        "tree_species": [
            {"name": "Oak", "growth_rate": 1.2, "carbon_rate": 21.8, "biodiversity_score": 8.5, "soil_improvement": 7.2, "cost_factor": 1.0},
            {"name": "Pine", "growth_rate": 1.8, "carbon_rate": 18.5, "biodiversity_score": 6.2, "soil_improvement": 5.8, "cost_factor": 0.8},
            {"name": "Maple", "growth_rate": 1.4, "carbon_rate": 19.6, "biodiversity_score": 7.8, "soil_improvement": 6.9, "cost_factor": 1.1},
            {"name": "Birch", "growth_rate": 2.1, "carbon_rate": 16.3, "biodiversity_score": 7.1, "soil_improvement": 6.4, "cost_factor": 0.9},
            {"name": "Eucalyptus", "growth_rate": 2.8, "carbon_rate": 22.4, "biodiversity_score": 5.5, "soil_improvement": 4.9, "cost_factor": 0.7},
            {"name": "Willow", "growth_rate": 3.2, "carbon_rate": 15.7, "biodiversity_score": 6.8, "soil_improvement": 8.1, "cost_factor": 0.6}
        ],
        "soil_types": [
            {"name": "Clay", "carbon_storage": 1.3, "water_retention": 0.8, "growth_modifier": 0.9},
            {"name": "Loam", "carbon_storage": 1.0, "water_retention": 1.0, "growth_modifier": 1.0},
            {"name": "Sandy", "carbon_storage": 0.7, "water_retention": 0.6, "growth_modifier": 0.8},
            {"name": "Peat", "carbon_storage": 1.8, "water_retention": 1.2, "growth_modifier": 1.1}
        ],
        "climate_zones": [
            {"name": "Temperate", "growth_factor": 1.0, "survival_rate": 0.85, "carbon_efficiency": 1.0},
            {"name": "Subtropical", "growth_factor": 1.3, "survival_rate": 0.78, "carbon_efficiency": 1.1},
            {"name": "Boreal", "growth_factor": 0.7, "survival_rate": 0.92, "carbon_efficiency": 0.8},
            {"name": "Mediterranean", "growth_factor": 0.9, "survival_rate": 0.76, "carbon_efficiency": 0.9}
        ],
        "ecosystem_services": {
            "air_quality": {"pm25_reduction": 0.15, "no2_reduction": 0.12, "so2_reduction": 0.08},
            "water_services": {"runoff_reduction": 0.25, "erosion_control": 0.30, "groundwater_recharge": 0.18},
            "biodiversity": {"habitat_creation": 0.22, "pollinator_support": 0.28, "wildlife_corridor": 0.19},
            "climate": {"cooling_effect": 2.1, "humidity_regulation": 0.15, "wind_protection": 0.35}
        },
        "economic_factors": {
            "carbon_credit_price": 45,
            "maintenance_cost_per_tree": 8.5,
            "initial_planting_cost": 12.3,
            "monitoring_cost_annual": 2100,
            "property_value_increase": 0.08
        },
        "risk_factors": {
            "climate_change": 0.15,
            "disease_outbreak": 0.08,
            "fire_risk": 0.12,
            "drought_stress": 0.18,
            "human_interference": 0.06
        }
    }

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #2E8B57;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-container {
        background-color: #F0F8FF;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #2E8B57;
        margin: 1rem 0;
    }
    .prediction-box {
        background-color: #E6F3FF;
        padding: 2rem;
        border-radius: 15px;
        margin: 1rem 0;
        text-align: center;
        border: 2px solid #2E8B57;
    }
    .info-box {
        background-color: #F0F8FF;
        padding: 1rem;
        border-radius: 10px;
        border-left: 4px solid #FFD700;
        margin: 1rem 0;
    }
    .risk-high { color: #DC143C; font-weight: bold; }
    .risk-medium { color: #FF8C00; font-weight: bold; }
    .risk-low { color: #228B22; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

# Advanced Prediction Models
class AfforestationModel:
    def __init__(self, data):
        self.data = data
        
    def predict_carbon_sequestration(self, params):
        """Enhanced carbon sequestration prediction with multiple components"""
        species_data = next(s for s in self.data["tree_species"] if s["name"] == params["species"])
        soil_data = next(s for s in self.data["soil_types"] if s["name"] == params["soil_type"])
        climate_data = next(s for s in self.data["climate_zones"] if s["name"] == params["climate_zone"])
        
        base_carbon = species_data["carbon_rate"]
        growth_modifier = species_data["growth_rate"] * soil_data["growth_modifier"] * climate_data["growth_factor"]
        carbon_efficiency = climate_data["carbon_efficiency"]
        
        # Advanced carbon modeling with multiple components
        results = {}
        for year in [5, 10, 20, 50]:
            # Non-linear growth curve
            growth_factor = (1 - np.exp(-0.1 * year)) * growth_modifier
            
            # Above-ground biomass carbon
            above_ground = base_carbon * growth_factor * carbon_efficiency * params["dbh_cm"] * 0.1
            
            # Below-ground carbon (roots)
            below_ground = above_ground * 0.25
            
            # Soil carbon enhancement
            soil_carbon = soil_data["carbon_storage"] * species_data["soil_improvement"] * year * 0.5
            
            # Total carbon sequestration
            total_carbon = above_ground + below_ground + soil_carbon
            
            results[f"carbon_{year}_years"] = {
                "total_kg": round(total_carbon, 2),
                "above_ground_kg": round(above_ground, 2),
                "below_ground_kg": round(below_ground, 2),
                "soil_carbon_kg": round(soil_carbon, 2),
                "annual_rate_kg": round(total_carbon / year, 2)
            }
            
        return results
    
    def predict_biodiversity_impact(self, params):
        """Biodiversity impact prediction using ML-inspired algorithms"""
        species_data = next(s for s in self.data["tree_species"] if s["name"] == params["species"])
        climate_data = next(s for s in self.data["climate_zones"] if s["name"] == params["climate_zone"])
        
        base_biodiversity = species_data["biodiversity_score"]
        climate_suitability = climate_data["survival_rate"]
        
        # Biodiversity components
        habitat_creation = base_biodiversity * 0.3 * climate_suitability
        pollinator_support = base_biodiversity * 0.25 * (1 + 0.1 * params["plantation_density"] / 1000)
        wildlife_corridor = base_biodiversity * 0.2 * min(1.0, params["num_trees"] / 5000)
        species_richness = base_biodiversity * 0.25 * (1.2 if params["mixed_planting"] else 0.8)
        
        total_score = habitat_creation + pollinator_support + wildlife_corridor + species_richness
        
        return {
            "total_score": round(total_score, 2),
            "habitat_creation": round(habitat_creation, 2),
            "pollinator_support": round(pollinator_support, 2),
            "wildlife_corridor": round(wildlife_corridor, 2),
            "species_richness": round(species_richness, 2),
            "suitability_rating": "High" if total_score > 7 else "Medium" if total_score > 4 else "Low"
        }
    
    def predict_ecosystem_services(self, params):
        """Comprehensive ecosystem services prediction"""
        species_data = next(s for s in self.data["tree_species"] if s["name"] == params["species"])
        
        # Air quality improvement
        pm25_reduction = params["num_trees"] * 0.0003 * species_data["carbon_rate"] / 20
        no2_reduction = params["num_trees"] * 0.0002 * species_data["carbon_rate"] / 20
        so2_reduction = params["num_trees"] * 0.0001 * species_data["carbon_rate"] / 20
        
        # Water services
        runoff_reduction = params["num_trees"] * 0.001 * species_data["soil_improvement"]
        erosion_control = params["num_trees"] * 0.0008 * species_data["soil_improvement"]
        groundwater_recharge = params["num_trees"] * 0.0005 * species_data["soil_improvement"]
        
        # Climate regulation
        cooling_effect = params["num_trees"] * 0.002  # Temperature reduction in °C
        humidity_regulation = params["num_trees"] * 0.0001
        
        return {
            "air_quality": {
                "pm25_reduction_kg": round(pm25_reduction, 3),
                "no2_reduction_kg": round(no2_reduction, 3),
                "so2_reduction_kg": round(so2_reduction, 3)
            },
            "water_services": {
                "runoff_reduction_m3": round(runoff_reduction, 2),
                "erosion_control_tons": round(erosion_control, 2),
                "groundwater_recharge_m3": round(groundwater_recharge, 2)
            },
            "climate_regulation": {
                "cooling_effect_celsius": round(cooling_effect, 3),
                "humidity_regulation_percent": round(humidity_regulation * 100, 2)
            }
        }
    
    def predict_economic_impact(self, params):
        """Economic impact forecasting with multiple revenue streams"""
        species_data = next(s for s in self.data["tree_species"] if s["name"] == params["species"])
        carbon_data = self.predict_carbon_sequestration(params)
        
        # Initial costs
        planting_cost = params["num_trees"] * self.data["economic_factors"]["initial_planting_cost"] * species_data["cost_factor"]
        
        # Annual costs
        maintenance_cost_annual = params["num_trees"] * self.data["economic_factors"]["maintenance_cost_per_tree"]
        monitoring_cost_annual = self.data["economic_factors"]["monitoring_cost_annual"]
        
        # Revenue streams
        results = {}
        for year in [5, 10, 20, 50]:
            carbon_revenue = (carbon_data[f"carbon_{year}_years"]["total_kg"] / 1000) * params["num_trees"] * self.data["economic_factors"]["carbon_credit_price"]
            
            # Property value increase (for nearby properties)
            property_value_increase = planting_cost * self.data["economic_factors"]["property_value_increase"] * year * 0.1
            
            # Total costs over time
            total_maintenance = maintenance_cost_annual * year
            total_monitoring = monitoring_cost_annual * year
            total_costs = planting_cost + total_maintenance + total_monitoring
            
            # Net present value calculation
            discount_rate = 0.05
            npv = -planting_cost
            for y in range(1, year + 1):
                annual_benefit = (carbon_revenue / year) + (property_value_increase / year)
                annual_cost = maintenance_cost_annual + monitoring_cost_annual
                npv += (annual_benefit - annual_cost) / ((1 + discount_rate) ** y)
            
            roi = ((carbon_revenue + property_value_increase - total_costs) / total_costs) * 100
            
            results[f"economic_{year}_years"] = {
                "carbon_revenue": round(carbon_revenue, 2),
                "property_value_increase": round(property_value_increase, 2),
                "total_costs": round(total_costs, 2),
                "net_benefit": round(carbon_revenue + property_value_increase - total_costs, 2),
                "roi_percent": round(roi, 2),
                "npv": round(npv, 2)
            }
            
        return results
    
    def assess_risks(self, params):
        """Comprehensive risk assessment using probabilistic modeling"""
        climate_data = next(s for s in self.data["climate_zones"] if s["name"] == params["climate_zone"])
        
        # Base risk factors
        base_risks = self.data["risk_factors"]
        
        # Climate-adjusted risks
        climate_risk = base_risks["climate_change"] * (1.2 if climate_data["name"] in ["Subtropical", "Mediterranean"] else 1.0)
        drought_risk = base_risks["drought_stress"] * (1.5 if params["climate_zone"] == "Mediterranean" else 1.0)
        fire_risk = base_risks["fire_risk"] * (1.3 if params["climate_zone"] in ["Mediterranean", "Boreal"] else 1.0)
        
        # Project-specific risk adjustments
        scale_risk_multiplier = min(1.5, 1.0 + (params["num_trees"] / 50000))  # Higher risk for larger projects
        species_diversity_bonus = 0.8 if params["mixed_planting"] else 1.0
        
        risks = {
            "climate_change": round(climate_risk * scale_risk_multiplier * species_diversity_bonus, 3),
            "disease_outbreak": round(base_risks["disease_outbreak"] * scale_risk_multiplier * species_diversity_bonus, 3),
            "fire_risk": round(fire_risk * scale_risk_multiplier, 3),
            "drought_stress": round(drought_risk * scale_risk_multiplier, 3),
            "human_interference": round(base_risks["human_interference"], 3)
        }
        
        # Overall risk score
        total_risk = sum(risks.values())
        success_probability = max(0.1, 1.0 - total_risk)
        
        risk_level = "High" if total_risk > 0.4 else "Medium" if total_risk > 0.2 else "Low"
        
        return {
            "individual_risks": risks,
            "total_risk_score": round(total_risk, 3),
            "success_probability": round(success_probability, 3),
            "risk_level": risk_level,
            "recommendations": self._get_risk_recommendations(risks, params)
        }
    
    def _get_risk_recommendations(self, risks, params):
        """Generate risk mitigation recommendations"""
        recommendations = []
        
        if risks["climate_change"] > 0.15:
            recommendations.append("Consider climate-resilient species selection")
        if risks["drought_stress"] > 0.2:
            recommendations.append("Implement irrigation systems and drought-resistant species")
        if risks["fire_risk"] > 0.15:
            recommendations.append("Create firebreaks and select fire-resistant species")
        if risks["disease_outbreak"] > 0.08:
            recommendations.append("Maintain species diversity and regular health monitoring")
        if not params["mixed_planting"]:
            recommendations.append("Consider mixed-species planting for resilience")
            
        return recommendations

# Visualization Functions
def create_carbon_timeline_chart(carbon_data, num_trees):
    """Create advanced carbon sequestration timeline with multiple components"""
    years = [5, 10, 20, 50]
    
    # Prepare data for stacked area chart
    above_ground = [carbon_data[f"carbon_{year}_years"]["above_ground_kg"] * num_trees / 1000 for year in years]
    below_ground = [carbon_data[f"carbon_{year}_years"]["below_ground_kg"] * num_trees / 1000 for year in years]
    soil_carbon = [carbon_data[f"carbon_{year}_years"]["soil_carbon_kg"] * num_trees / 1000 for year in years]
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=years, y=above_ground,
        mode='lines+markers',
        name='Above-ground Biomass',
        fill='tozeroy',
        line=dict(color='#2E8B57'),
        hovertemplate='Year %{x}<br>Above-ground: %{y:.1f} tons<extra></extra>'
    ))
    
    fig.add_trace(go.Scatter(
        x=years, y=[a + b for a, b in zip(above_ground, below_ground)],
        mode='lines+markers',
        name='Root System',
        fill='tonexty',
        line=dict(color='#8FBC8F'),
        hovertemplate='Year %{x}<br>Roots: %{customdata:.1f} tons<extra></extra>',
        customdata=below_ground
    ))
    
    fig.add_trace(go.Scatter(
        x=years, y=[a + b + s for a, b, s in zip(above_ground, below_ground, soil_carbon)],
        mode='lines+markers',
        name='Soil Carbon Enhancement',
        fill='tonexty',
        line=dict(color='#90EE90'),
        hovertemplate='Year %{x}<br>Soil: %{customdata:.1f} tons<extra></extra>',
        customdata=soil_carbon
    ))
    
    fig.update_layout(
        title=f'Carbon Sequestration Timeline ({num_trees:,} Trees)',
        xaxis_title='Years',
        yaxis_title='Carbon Sequestered (Metric Tons)',
        hovermode='x unified',
        showlegend=True,
        height=500
    )
    
    return fig

def create_biodiversity_radar_chart(biodiversity_data):
    """Create radar chart for biodiversity impact assessment"""
    categories = ['Habitat Creation', 'Pollinator Support', 'Wildlife Corridor', 'Species Richness']
    values = [
        biodiversity_data['habitat_creation'],
        biodiversity_data['pollinator_support'],
        biodiversity_data['wildlife_corridor'],
        biodiversity_data['species_richness']
    ]
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatterpolar(
        r=values,
        theta=categories,
        fill='toself',
        name='Biodiversity Impact',
        line=dict(color='#228B22'),
        fillcolor='rgba(34, 139, 34, 0.3)'
    ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 10])
        ),
        showlegend=True,
        title="Biodiversity Impact Assessment",
        height=400
    )
    
    return fig

def create_ecosystem_services_pie_chart(ecosystem_data):
    """Create pie chart for ecosystem services distribution"""
    air_total = sum(ecosystem_data['air_quality'].values())
    water_total = sum(ecosystem_data['water_services'].values())
    climate_total = sum(ecosystem_data['climate_regulation'].values())
    
    # Normalize for visualization
    services = ['Air Quality Improvement', 'Water Services', 'Climate Regulation']
    values = [air_total * 100, water_total, climate_total * 1000]  # Scale for visibility
    
    fig = px.pie(
        values=values,
        names=services,
        title="Ecosystem Services Distribution",
        color_discrete_sequence=['#2E8B57', '#4682B4', '#DAA520']
    )
    
    fig.update_traces(textposition='inside', textinfo='percent+label')
    fig.update_layout(height=400)
    
    return fig

def create_economic_forecast_chart(economic_data):
    """Create economic impact forecast chart"""
    years = [5, 10, 20, 50]
    
    revenue = [economic_data[f"economic_{year}_years"]["carbon_revenue"] + 
               economic_data[f"economic_{year}_years"]["property_value_increase"] for year in years]
    costs = [economic_data[f"economic_{year}_years"]["total_costs"] for year in years]
    net_benefit = [economic_data[f"economic_{year}_years"]["net_benefit"] for year in years]
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        x=years,
        y=revenue,
        name='Total Revenue',
        marker_color='#2E8B57',
        yaxis='y'
    ))
    
    fig.add_trace(go.Bar(
        x=years,
        y=costs,
        name='Total Costs',
        marker_color='#DC143C',
        yaxis='y'
    ))
    
    fig.add_trace(go.Scatter(
        x=years,
        y=net_benefit,
        mode='lines+markers',
        name='Net Benefit',
        line=dict(color='#FFD700', width=3),
        marker=dict(size=8),
        yaxis='y'
    ))
    
    fig.update_layout(
        title='Economic Impact Forecast',
        xaxis_title='Years',
        yaxis_title='Amount (USD)',
        barmode='group',
        height=500,
        hovermode='x unified'
    )
    
    return fig

def create_risk_assessment_gauge(risk_data):
    """Create gauge chart for risk assessment"""
    risk_score = risk_data["total_risk_score"]
    success_prob = risk_data["success_probability"]
    
    fig = go.Figure(go.Indicator(
        mode = "gauge+number+delta",
        value = success_prob * 100,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': "Project Success Probability (%)"},
        delta = {'reference': 80},
        gauge = {
            'axis': {'range': [None, 100]},
            'bar': {'color': "darkgreen"},
            'steps': [
                {'range': [0, 50], 'color': "lightgray"},
                {'range': [50, 80], 'color': "gray"}],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 90}}))
    
    fig.update_layout(height=300)
    
    return fig

def create_comparison_heatmap(scenarios_data):
    """Create heatmap for scenario comparison"""
    if not scenarios_data or len(scenarios_data) < 2:
        return go.Figure().add_annotation(text="Need at least 2 scenarios for comparison", showarrow=False)
    
    scenarios = list(scenarios_data.keys())
    metrics = ['Carbon (20yr)', 'Biodiversity Score', 'Economic ROI (%)', 'Success Probability (%)']
    
    # Extract data for heatmap
    heatmap_data = []
    for scenario in scenarios:
        data = scenarios_data[scenario]
        row = [
            data['carbon']['carbon_20_years']['total_kg'] * data['params']['num_trees'] / 1000,  # Convert to tons
            data['biodiversity']['total_score'],
            data['economic']['economic_20_years']['roi_percent'],
            data['risk']['success_probability'] * 100
        ]
        heatmap_data.append(row)
    
    fig = px.imshow(
        heatmap_data,
        x=metrics,
        y=scenarios,
        aspect="auto",
        color_continuous_scale="RdYlGn",
        title="Scenario Comparison Heatmap"
    )
    
    fig.update_layout(height=400)
    
    return fig

# Main Application
def main():
    # Header
    st.markdown('<h1 class="main-header">🌳 Advanced Afforestation Impact Calculator</h1>', unsafe_allow_html=True)
    
    st.markdown("""
    <div class="info-box">
    <h3>🎯 Advanced Forest Analytics Platform</h3>
    <p>This enhanced calculator provides comprehensive analysis of afforestation projects using AI-powered models for carbon sequestration, biodiversity impact, ecosystem services, economic forecasting, and risk assessment.</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Load data
    data = load_application_data()
    model = AfforestationModel(data)
    
    # Sidebar - Enhanced Input Parameters
    st.sidebar.header("🌱 Project Configuration")
    
    # Basic Tree Parameters
    st.sidebar.subheader("Tree Characteristics")
    species = st.sidebar.selectbox(
        "Primary Tree Species",
        options=[s["name"] for s in data["tree_species"]],
        index=0,
        help="Select the primary tree species for your project"
    )
    
    dbh_cm = st.sidebar.slider(
        "Expected DBH at Maturity (cm)",
        min_value=5.0,
        max_value=80.0,
        value=25.0,
        step=1.0,
        help="Diameter at Breast Height expected at maturity"
    )
    
    height_m = st.sidebar.slider(
        "Expected Height at Maturity (m)",
        min_value=3.0,
        max_value=40.0,
        value=15.0,
        step=1.0,
        help="Expected tree height at maturity"
    )
    
    # Environmental Factors
    st.sidebar.subheader("Environmental Conditions")
    soil_type = st.sidebar.selectbox(
        "Soil Type",
        options=[s["name"] for s in data["soil_types"]],
        index=1,
        help="Primary soil type of the planting site"
    )
    
    climate_zone = st.sidebar.selectbox(
        "Climate Zone",
        options=[c["name"] for c in data["climate_zones"]],
        index=0,
        help="Climate classification of the project area"
    )
    
    altitude = st.sidebar.slider(
        "Altitude (m)",
        min_value=0,
        max_value=3000,
        value=200,
        step=50,
        help="Altitude above sea level"
    )
    
    annual_rainfall = st.sidebar.slider(
        "Annual Rainfall (mm)",
        min_value=200,
        max_value=3000,
        value=800,
        step=50,
        help="Average annual rainfall"
    )
    
    # Project Parameters
    st.sidebar.subheader("Project Details")
    num_trees = st.sidebar.number_input(
        "Number of Trees",
        min_value=100,
        max_value=1000000,
        value=10000,
        step=1000,
        help="Total number of trees in the project"
    )
    
    plantation_density = st.sidebar.slider(
        "Planting Density (trees/ha)",
        min_value=100,
        max_value=2500,
        value=1000,
        step=100,
        help="Number of trees per hectare"
    )
    
    mixed_planting = st.sidebar.checkbox(
        "Mixed Species Planting",
        value=False,
        help="Check if using multiple species (reduces risk)"
    )
    
    maintenance_level = st.sidebar.selectbox(
        "Maintenance Level",
        options=["Basic", "Standard", "Intensive"],
        index=1,
        help="Expected level of ongoing maintenance"
    )
    
    # Compile parameters
    params = {
        "species": species,
        "dbh_cm": dbh_cm,
        "height_m": height_m,
        "soil_type": soil_type,
        "climate_zone": climate_zone,
        "altitude": altitude,
        "annual_rainfall": annual_rainfall,
        "num_trees": num_trees,
        "plantation_density": plantation_density,
        "mixed_planting": mixed_planting,
        "maintenance_level": maintenance_level
    }
    
    # Navigation tabs
    tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs([
        "📊 Overview",
        "🌱 Carbon Analysis",
        "🦋 Biodiversity",
        "🌿 Ecosystem Services",
        "💰 Economic Impact",
        "⚠️ Risk Assessment",
        "📈 Forecasting",
        "🔍 Scenarios"
    ])
    
    # Run predictions
    carbon_prediction = model.predict_carbon_sequestration(params)
    biodiversity_prediction = model.predict_biodiversity_impact(params)
    ecosystem_prediction = model.predict_ecosystem_services(params)
    economic_prediction = model.predict_economic_impact(params)
    risk_assessment = model.assess_risks(params)
    
    # Overview Tab
    with tab1:
        st.header("🌳 Project Overview Dashboard")
        
        # Key metrics row
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown("""
            <div class="prediction-box">
            <h3>🌱 20-Year Carbon</h3>
            <h2 style="color: #2E8B57;">{:,.0f} tons</h2>
            <p>Total CO₂ Sequestered</p>
            </div>
            """.format(carbon_prediction["carbon_20_years"]["total_kg"] * num_trees / 1000), unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div class="prediction-box">
            <h3>🦋 Biodiversity Impact</h3>
            <h2 style="color: #2E8B57;">{:.1f}/10</h2>
            <p>{}</p>
            </div>
            """.format(biodiversity_prediction["total_score"], biodiversity_prediction["suitability_rating"]), unsafe_allow_html=True)
        
        with col3:
            economic_20 = economic_prediction["economic_20_years"]
            st.markdown("""
            <div class="prediction-box">
            <h3>💰 Economic ROI</h3>
            <h2 style="color: #2E8B57;">{:.1f}%</h2>
            <p>20-Year Return</p>
            </div>
            """.format(economic_20["roi_percent"]), unsafe_allow_html=True)
        
        with col4:
            risk_color = "🔴" if risk_assessment["risk_level"] == "High" else "🟡" if risk_assessment["risk_level"] == "Medium" else "🟢"
            st.markdown("""
            <div class="prediction-box">
            <h3>⚠️ Success Probability</h3>
            <h2 style="color: #2E8B57;">{:.0f}%</h2>
            <p>{} {} Risk</p>
            </div>
            """.format(risk_assessment["success_probability"] * 100, risk_color, risk_assessment["risk_level"]), unsafe_allow_html=True)
        
        # Quick insights
        st.subheader("🔍 Key Insights")
        col1, col2 = st.columns(2)
        
        with col1:
            st.info(f"""
            **Project Scale:** {num_trees:,} {species} trees across {num_trees/plantation_density:.1f} hectares
            
            **Environmental Benefits:**
            - Annual CO₂ absorption: {carbon_prediction["carbon_20_years"]["annual_rate_kg"] * num_trees / 1000:.0f} tons
            - Air pollution reduction: {ecosystem_prediction["air_quality"]["pm25_reduction_kg"]*365:.1f} kg PM2.5/year
            - Water runoff reduction: {ecosystem_prediction["water_services"]["runoff_reduction_m3"]:.0f} m³/year
            """)
        
        with col2:
            st.success(f"""
            **Economic Overview:**
            - Initial investment: ${economic_20["total_costs"]:,.0f}
            - 20-year revenue: ${economic_20["carbon_revenue"] + economic_20["property_value_increase"]:,.0f}
            - Net benefit: ${economic_20["net_benefit"]:,.0f}
            - Break-even: ~{max(1, int(economic_20["total_costs"] / (economic_20["carbon_revenue"]/20)))} years
            """)
    
    # Carbon Analysis Tab
    with tab2:
        st.header("🌱 Advanced Carbon Sequestration Analysis")
        
        # Carbon timeline chart
        carbon_chart = create_carbon_timeline_chart(carbon_prediction, num_trees)
        st.plotly_chart(carbon_chart, use_container_width=True)
        
        # Detailed breakdown
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Carbon Sequestration by Time Period")
            carbon_df = pd.DataFrame({
                "Time Period": ["5 Years", "10 Years", "20 Years", "50 Years"],
                "Total (tons)": [carbon_prediction[f"carbon_{y}_years"]["total_kg"] * num_trees / 1000 for y in [5, 10, 20, 50]],
                "Above-ground (tons)": [carbon_prediction[f"carbon_{y}_years"]["above_ground_kg"] * num_trees / 1000 for y in [5, 10, 20, 50]],
                "Below-ground (tons)": [carbon_prediction[f"carbon_{y}_years"]["below_ground_kg"] * num_trees / 1000 for y in [5, 10, 20, 50]],
                "Soil Carbon (tons)": [carbon_prediction[f"carbon_{y}_years"]["soil_carbon_kg"] * num_trees / 1000 for y in [5, 10, 20, 50]]
            })
            st.dataframe(carbon_df)
        
        with col2:
            # Carbon components pie chart for 20-year period
            carbon_20 = carbon_prediction["carbon_20_years"]
            fig_pie = px.pie(
                values=[
                    carbon_20["above_ground_kg"] * num_trees,
                    carbon_20["below_ground_kg"] * num_trees,
                    carbon_20["soil_carbon_kg"] * num_trees
                ],
                names=["Above-ground Biomass", "Root System", "Soil Enhancement"],
                title="Carbon Storage Distribution (20 Years)",
                color_discrete_sequence=['#2E8B57', '#8FBC8F', '#90EE90']
            )
            st.plotly_chart(fig_pie, use_container_width=True)
    
    # Biodiversity Tab
    with tab3:
        st.header("🦋 Biodiversity Impact Assessment")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Biodiversity radar chart
            bio_radar = create_biodiversity_radar_chart(biodiversity_prediction)
            st.plotly_chart(bio_radar, use_container_width=True)
        
        with col2:
            st.subheader("Biodiversity Metrics")
            st.metric("Overall Biodiversity Score", f"{biodiversity_prediction['total_score']:.1f}/10.0")
            st.metric("Habitat Creation", f"{biodiversity_prediction['habitat_creation']:.1f}")
            st.metric("Pollinator Support", f"{biodiversity_prediction['pollinator_support']:.1f}")
            st.metric("Wildlife Corridor Value", f"{biodiversity_prediction['wildlife_corridor']:.1f}")
            st.metric("Species Richness Enhancement", f"{biodiversity_prediction['species_richness']:.1f}")
            
            suitability_color = "🟢" if biodiversity_prediction['suitability_rating'] == "High" else "🟡" if biodiversity_prediction['suitability_rating'] == "Medium" else "🔴"
            st.info(f"**Habitat Suitability:** {suitability_color} {biodiversity_prediction['suitability_rating']}")
        
        # Biodiversity recommendations
        st.subheader("🌿 Biodiversity Enhancement Recommendations")
        if biodiversity_prediction['total_score'] < 5:
            st.warning("Consider mixed-species planting to improve biodiversity outcomes")
        
        st.info("""
        **Species-Specific Benefits:**
        - Native wildlife attraction potential based on species characteristics
        - Pollinator support varies by flowering patterns and nectar production
        - Habitat complexity increases with canopy structure and understory development
        - Wildlife corridor effectiveness depends on project scale and connectivity
        """)
    
    # Ecosystem Services Tab
    with tab4:
        st.header("🌿 Ecosystem Services Analysis")
        
        # Ecosystem services pie chart
        eco_pie = create_ecosystem_services_pie_chart(ecosystem_prediction)
        st.plotly_chart(eco_pie, use_container_width=True)
        
        # Detailed metrics
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.subheader("🌬️ Air Quality Improvement")
            air_data = ecosystem_prediction["air_quality"]
            st.metric("PM2.5 Reduction (Annual)", f"{air_data['pm25_reduction_kg'] * 365:.1f} kg")
            st.metric("NO₂ Reduction (Annual)", f"{air_data['no2_reduction_kg'] * 365:.1f} kg")
            st.metric("SO₂ Reduction (Annual)", f"{air_data['so2_reduction_kg'] * 365:.1f} kg")
        
        with col2:
            st.subheader("💧 Water Services")
            water_data = ecosystem_prediction["water_services"]
            st.metric("Runoff Reduction (Annual)", f"{water_data['runoff_reduction_m3']:.0f} m³")
            st.metric("Erosion Control (Annual)", f"{water_data['erosion_control_tons']:.1f} tons")
            st.metric("Groundwater Recharge", f"{water_data['groundwater_recharge_m3']:.0f} m³")
        
        with col3:
            st.subheader("🌡️ Climate Regulation")
            climate_data = ecosystem_prediction["climate_regulation"]
            st.metric("Cooling Effect", f"{climate_data['cooling_effect_celsius']:.2f}°C")
            st.metric("Humidity Regulation", f"{climate_data['humidity_regulation_percent']:.2f}%")
        
        # Health benefits estimation
        st.subheader("🏥 Estimated Health Benefits")
        pm25_health_value = air_data['pm25_reduction_kg'] * 365 * 50  # $50 per kg PM2.5 reduction
        st.success(f"""
        **Annual Health Benefits (estimated):**
        - PM2.5 reduction health value: ${pm25_health_value:,.0f}
        - Reduced respiratory illness cases: {air_data['pm25_reduction_kg'] * 365 * 0.01:.0f}
        - Improved air quality for local community
        """)
    
    # Economic Impact Tab
    with tab5:
        st.header("💰 Economic Impact Analysis")
        
        # Economic forecast chart
        econ_chart = create_economic_forecast_chart(economic_prediction)
        st.plotly_chart(econ_chart, use_container_width=True)
        
        # Economic summary table
        st.subheader("📊 Economic Projections Summary")
        econ_df = pd.DataFrame({
            "Time Period": ["5 Years", "10 Years", "20 Years", "50 Years"],
            "Carbon Revenue ($)": [economic_prediction[f"economic_{y}_years"]["carbon_revenue"] for y in [5, 10, 20, 50]],
            "Total Costs ($)": [economic_prediction[f"economic_{y}_years"]["total_costs"] for y in [5, 10, 20, 50]],
            "Net Benefit ($)": [economic_prediction[f"economic_{y}_years"]["net_benefit"] for y in [5, 10, 20, 50]],
            "ROI (%)": [economic_prediction[f"economic_{y}_years"]["roi_percent"] for y in [5, 10, 20, 50]],
            "NPV ($)": [economic_prediction[f"economic_{y}_years"]["npv"] for y in [5, 10, 20, 50]]
        })
        st.dataframe(econ_df)
        
        # Investment analysis
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("💳 Investment Breakdown")
            econ_20 = economic_prediction["economic_20_years"]
            investment_data = {
                "Initial Planting": num_trees * data["economic_factors"]["initial_planting_cost"],
                "20-Year Maintenance": num_trees * data["economic_factors"]["maintenance_cost_per_tree"] * 20,
                "Monitoring Costs": data["economic_factors"]["monitoring_cost_annual"] * 20
            }
            
            fig_investment = px.pie(
                values=list(investment_data.values()),
                names=list(investment_data.keys()),
                title="Cost Distribution (20 Years)"
            )
            st.plotly_chart(fig_investment, use_container_width=True)
        
        with col2:
            st.subheader("💹 Revenue Streams")
            st.metric("Carbon Credit Revenue (20yr)", f"${econ_20['carbon_revenue']:,.0f}")
            st.metric("Property Value Increase", f"${econ_20['property_value_increase']:,.0f}")
            st.metric("Break-even Point", f"~{max(1, int(econ_20['total_costs'] / (econ_20['carbon_revenue']/20)))} years")
            
            if econ_20['roi_percent'] > 20:
                st.success(f"🎉 Excellent ROI: {econ_20['roi_percent']:.1f}%")
            elif econ_20['roi_percent'] > 10:
                st.info(f"✅ Good ROI: {econ_20['roi_percent']:.1f}%")
            else:
                st.warning(f"⚠️ Marginal ROI: {econ_20['roi_percent']:.1f}%")
    
    # Risk Assessment Tab
    with tab6:
        st.header("⚠️ Risk Assessment & Mitigation")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Risk gauge chart
            risk_gauge = create_risk_assessment_gauge(risk_assessment)
            st.plotly_chart(risk_gauge, use_container_width=True)
        
        with col2:
            st.subheader("🎯 Risk Factors Analysis")
            risk_data = risk_assessment["individual_risks"]
            for risk_name, risk_value in risk_data.items():
                risk_percent = risk_value * 100
                if risk_percent > 15:
                    risk_class = "risk-high"
                elif risk_percent > 8:
                    risk_class = "risk-medium"
                else:
                    risk_class = "risk-low"
                
                st.markdown(f'<p class="{risk_class}">{risk_name.replace("_", " ").title()}: {risk_percent:.1f}%</p>', unsafe_allow_html=True)
        
        # Risk mitigation recommendations
        st.subheader("🛡️ Risk Mitigation Recommendations")
        for recommendation in risk_assessment["recommendations"]:
            st.info(f"• {recommendation}")
        
        # Risk over time simulation
        st.subheader("📈 Risk Profile Over Time")
        years_risk = list(range(1, 21))
        base_risk = risk_assessment["total_risk_score"]
        
        # Simulate risk reduction over time as trees mature
        risk_over_time = [base_risk * (1 - 0.02 * year) for year in years_risk]  # 2% risk reduction per year
        success_over_time = [max(0.1, 1 - risk) for risk in risk_over_time]
        
        fig_risk_time = go.Figure()
        fig_risk_time.add_trace(go.Scatter(
            x=years_risk,
            y=[s * 100 for s in success_over_time],
            mode='lines+markers',
            name='Success Probability',
            line=dict(color='#2E8B57', width=3)
        ))
        
        fig_risk_time.update_layout(
            title='Project Success Probability Over Time',
            xaxis_title='Years',
            yaxis_title='Success Probability (%)',
            hovermode='x unified',
            height=400
        )
        
        st.plotly_chart(fig_risk_time, use_container_width=True)
    
    # Forecasting Tab
    with tab7:
        st.header("📈 Advanced Forecasting & Projections")
        
        # Long-term carbon projections with uncertainty
        st.subheader("🌱 50-Year Carbon Sequestration Forecast")
        
        years_forecast = list(range(1, 51))
        base_annual_carbon = carbon_prediction["carbon_20_years"]["annual_rate_kg"] * num_trees / 1000
        
        # Create uncertainty bands
        carbon_forecast_mean = []
        carbon_forecast_upper = []
        carbon_forecast_lower = []
        
        for year in years_forecast:
            # Non-linear growth curve with saturation
            growth_factor = (1 - np.exp(-0.08 * year)) * 1.2
            mean_value = base_annual_carbon * growth_factor * year
            
            # Add uncertainty (increases with time)
            uncertainty = 0.15 + 0.005 * year  # 15% base uncertainty + 0.5% per year
            upper_value = mean_value * (1 + uncertainty)
            lower_value = mean_value * (1 - uncertainty)
            
            carbon_forecast_mean.append(mean_value)
            carbon_forecast_upper.append(upper_value)
            carbon_forecast_lower.append(lower_value)
        
        fig_forecast = go.Figure()
        
        # Add uncertainty band
        fig_forecast.add_trace(go.Scatter(
            x=years_forecast + years_forecast[::-1],
            y=carbon_forecast_upper + carbon_forecast_lower[::-1],
            fill='toself',
            fillcolor='rgba(46, 139, 87, 0.2)',
            line=dict(color='rgba(255,255,255,0)'),
            name='Uncertainty Range',
            hoverinfo="skip"
        ))
        
        # Add mean forecast
        fig_forecast.add_trace(go.Scatter(
            x=years_forecast,
            y=carbon_forecast_mean,
            mode='lines',
            name='Expected Carbon Sequestration',
            line=dict(color='#2E8B57', width=3)
        ))
        
        fig_forecast.update_layout(
            title='Long-term Carbon Sequestration Forecast (with Uncertainty)',
            xaxis_title='Years',
            yaxis_title='Cumulative Carbon Sequestered (tons)',
            hovermode='x unified',
            height=500
        )
        
        st.plotly_chart(fig_forecast, use_container_width=True)
        
        # Climate change impact scenarios
        st.subheader("🌡️ Climate Change Impact Scenarios")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.info("""
            **Optimistic Scenario (+1.5°C)**
            - Moderate temperature increase
            - Stable precipitation patterns
            - Enhanced CO₂ fertilization effect
            - Carbon sequestration: +15%
            """)
        
        with col2:
            st.warning("""
            **Realistic Scenario (+2.5°C)**
            - Significant temperature increase
            - Variable precipitation
            - Increased drought stress
            - Carbon sequestration: -10%
            """)
        
        with col3:
            st.error("""
            **Pessimistic Scenario (+4°C)**
            - Severe temperature increase
            - Frequent extreme weather
            - High mortality risk
            - Carbon sequestration: -35%
            """)
        
        # Market forecast for carbon credits
        st.subheader("💹 Carbon Credit Price Forecast")
        
        current_price = data["economic_factors"]["carbon_credit_price"]
        years_market = list(range(2025, 2076))
        
        # Simple linear growth model for carbon prices
        price_growth_rate = 0.05  # 5% annual growth
        carbon_prices = [current_price * ((1 + price_growth_rate) ** (year - 2025)) for year in years_market]
        
        fig_market = go.Figure()
        fig_market.add_trace(go.Scatter(
            x=years_market,
            y=carbon_prices,
            mode='lines+markers',
            name='Carbon Credit Price',
            line=dict(color='#DAA520', width=3)
        ))
        
        fig_market.update_layout(
            title='Carbon Credit Price Forecast (5% Annual Growth)',
            xaxis_title='Year',
            yaxis_title='Price per Ton CO₂ (USD)',
            height=400
        )
        
        st.plotly_chart(fig_market, use_container_width=True)
    
    # Scenarios Tab
    with tab8:
        st.header("🔍 Scenario Analysis & Comparison")
        
        # Initialize session state for scenarios
        if 'scenarios' not in st.session_state:
            st.session_state.scenarios = {}
        
        st.subheader("Create and Compare Scenarios")
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.write("**Add New Scenario:**")
            scenario_name = st.text_input("Scenario Name", value=f"Scenario_{len(st.session_state.scenarios)+1}")
            
            # Quick scenario templates
            scenario_template = st.selectbox("Quick Templates", [
                "Custom",
                "Small Scale (1,000 trees)",
                "Medium Scale (10,000 trees)", 
                "Large Scale (100,000 trees)",
                "Mixed Species",
                "Single Species Intensive"
            ])
            
            if scenario_template != "Custom":
                if scenario_template == "Small Scale (1,000 trees)":
                    template_params = params.copy()
                    template_params["num_trees"] = 1000
                    template_params["plantation_density"] = 800
                elif scenario_template == "Medium Scale (10,000 trees)":
                    template_params = params.copy()
                    template_params["num_trees"] = 10000
                    template_params["plantation_density"] = 1200
                elif scenario_template == "Large Scale (100,000 trees)":
                    template_params = params.copy()
                    template_params["num_trees"] = 100000
                    template_params["plantation_density"] = 1500
                elif scenario_template == "Mixed Species":
                    template_params = params.copy()
                    template_params["mixed_planting"] = True
                    template_params["species"] = "Oak"  # Primary species
                else:  # Single Species Intensive
                    template_params = params.copy()
                    template_params["mixed_planting"] = False
                    template_params["plantation_density"] = 2000
                    template_params["maintenance_level"] = "Intensive"
            else:
                template_params = params.copy()
            
            if st.button("Add Scenario"):
                # Calculate all predictions for the scenario
                scenario_data = {
                    'params': template_params,
                    'carbon': model.predict_carbon_sequestration(template_params),
                    'biodiversity': model.predict_biodiversity_impact(template_params),
                    'ecosystem': model.predict_ecosystem_services(template_params),
                    'economic': model.predict_economic_impact(template_params),
                    'risk': model.assess_risks(template_params)
                }
                st.session_state.scenarios[scenario_name] = scenario_data
                st.success(f"Added scenario: {scenario_name}")
        
        with col2:
            if st.session_state.scenarios:
                st.write("**Scenario Comparison:**")
                
                # Create comparison table
                comparison_data = []
                for name, data in st.session_state.scenarios.items():
                    row = {
                        "Scenario": name,
                        "Trees": f"{data['params']['num_trees']:,}",
                        "Species": data['params']['species'],
                        "Climate": data['params']['climate_zone'],
                        "20yr Carbon (tons)": f"{data['carbon']['carbon_20_years']['total_kg'] * data['params']['num_trees'] / 1000:.0f}",
                        "Bio Score": f"{data['biodiversity']['total_score']:.1f}",
                        "ROI (%)": f"{data['economic']['economic_20_years']['roi_percent']:.1f}",
                        "Success %": f"{data['risk']['success_probability']*100:.0f}"
                    }
                    comparison_data.append(row)
                
                comparison_df = pd.DataFrame(comparison_data)
                st.dataframe(comparison_df, use_container_width=True)
                
                # Clear scenarios button
                if st.button("Clear All Scenarios"):
                    st.session_state.scenarios = {}
                    st.rerun()
        
        # Scenario comparison visualizations
        if len(st.session_state.scenarios) >= 2:
            st.subheader("📊 Visual Scenario Comparison")
            
            # Comparison heatmap
            heatmap_chart = create_comparison_heatmap(st.session_state.scenarios)
            st.plotly_chart(heatmap_chart, use_container_width=True)
            
            # Multi-metric comparison
            col1, col2 = st.columns(2)
            
            with col1:
                # Carbon comparison
                scenario_names = list(st.session_state.scenarios.keys())
                carbon_values = [st.session_state.scenarios[name]['carbon']['carbon_20_years']['total_kg'] * 
                               st.session_state.scenarios[name]['params']['num_trees'] / 1000 for name in scenario_names]
                
                fig_carbon_comp = px.bar(
                    x=scenario_names,
                    y=carbon_values,
                    title="Carbon Sequestration Comparison (20 years)",
                    labels={'x': 'Scenario', 'y': 'Carbon (tons)'},
                    color=carbon_values,
                    color_continuous_scale='Greens'
                )
                st.plotly_chart(fig_carbon_comp, use_container_width=True)
            
            with col2:
                # ROI comparison
                roi_values = [st.session_state.scenarios[name]['economic']['economic_20_years']['roi_percent'] 
                             for name in scenario_names]
                
                fig_roi_comp = px.bar(
                    x=scenario_names,
                    y=roi_values,
                    title="Economic ROI Comparison (20 years)",
                    labels={'x': 'Scenario', 'y': 'ROI (%)'},
                    color=roi_values,
                    color_continuous_scale='RdYlGn'
                )
                st.plotly_chart(fig_roi_comp, use_container_width=True)
    
    # Export functionality
    st.sidebar.markdown("---")
    st.sidebar.subheader("📥 Export Results")
    
    if st.sidebar.button("Generate Comprehensive Report"):
        # Create detailed report
        report_data = {
            "Project Parameters": params,
            "Carbon Sequestration": carbon_prediction,
            "Biodiversity Assessment": biodiversity_prediction,
            "Ecosystem Services": ecosystem_prediction,
            "Economic Analysis": economic_prediction,
            "Risk Assessment": risk_assessment
        }
        
        # Convert to DataFrame for CSV export
        summary_data = {
            "Metric": [
                "Total Trees", "Species", "Climate Zone", "Soil Type",
                "20yr Carbon (tons)", "Biodiversity Score", "Economic ROI (%)", "Success Probability (%)"
            ],
            "Value": [
                f"{params['num_trees']:,}",
                params['species'],
                params['climate_zone'],
                params['soil_type'],
                f"{carbon_prediction['carbon_20_years']['total_kg'] * params['num_trees'] / 1000:.0f}",
                f"{biodiversity_prediction['total_score']:.1f}",
                f"{economic_prediction['economic_20_years']['roi_percent']:.1f}",
                f"{risk_assessment['success_probability']*100:.0f}"
            ]
        }
        
        summary_df = pd.DataFrame(summary_data)
        
        # Create downloadable CSV
        csv_buffer = io.StringIO()
        summary_df.to_csv(csv_buffer, index=False)
        csv_data = csv_buffer.getvalue()
        
        st.sidebar.download_button(
            label="📊 Download Summary Report (CSV)",
            data=csv_data,
            file_name=f"afforestation_analysis_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
            mime="text/csv"
        )
        
        st.sidebar.success("Report generated successfully!")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666;">
    <p>🌳 Advanced Afforestation Impact Calculator | Powered by AI & Machine Learning</p>
    <p>Built for comprehensive forest management, carbon assessment, and environmental impact analysis</p>
    <p><em>Enhanced with predictive analytics, risk modeling, and multi-scenario planning</em></p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()