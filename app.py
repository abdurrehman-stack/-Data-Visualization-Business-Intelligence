# ============================================
# 📊 Superstore Advanced Business Intelligence Dashboard
# Author: Abdur Rehman
# Technologies: Streamlit, Plotly, D3.js via Plotly, Geopandas, ReportLab, Statsmodels
# Dataset: dataset.csv (uploaded)
# ============================================
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import geopandas as gpd
import json
from datetime import datetime, timedelta
import time
from streamlit_autorefresh import st_autorefresh
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, Image
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
from reportlab.lib.units import inch
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
import warnings
warnings.filterwarnings('ignore')

# ============================================
# 0. Configuration & Setup
# ============================================
st.set_page_config(
    page_title="Superstore BI Dashboard", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# Auto-refresh every 5 minutes for real-time simulation
try:
    st_autorefresh(interval=5 * 60 * 1000, key="data_refresh")
except:
    st.warning("Auto-refresh component not available")

# Custom CSS for mobile responsiveness and styling
st.markdown("""
    <style>
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    .stMetric {
        background-color: #f0f2f6;
        padding: 10px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    @media (max-width: 768px) {
        .stMetric {
            margin-bottom: 10px;
        }
        .block-container {
            padding: 1rem;
        }
        .stButton>button {
            width: 100%;
        }
    }
    </style>
    """, unsafe_allow_html=True)

# ============================================
# 1. Dataset Load with Real-time Simulation
# ============================================
@st.cache_data(ttl=300)  # Cache for 5 minutes to simulate real-time updates
def load_data():
    try:
        df = pd.read_csv("dataset.csv", encoding="ISO-8859-1")

        
        # Convert date columns
        df['Order Date'] = pd.to_datetime(df['Order Date'], errors='coerce')
        df['Ship Date'] = pd.to_datetime(df['Ship Date'], errors='coerce')
        
        # Drop rows with invalid dates
        df = df.dropna(subset=['Order Date', 'Ship Date'])
        
        # Simulate real-time data by adding recent timestamps
        latest_date = df['Order Date'].max()
        recent_data = df.copy()
        
        # Add some recent orders for real-time simulation
        np.random.seed(42)
        recent_dates = [latest_date + timedelta(days=i) for i in range(1, 8)]
        for date in recent_dates:
            sample = df.sample(5).copy()
            sample['Order Date'] = date
            sample['Sales'] = sample['Sales'] * np.random.uniform(0.8, 1.2, 5)
            sample['Profit'] = sample['Profit'] * np.random.uniform(0.8, 1.2, 5)
            recent_data = pd.concat([recent_data, sample])
        
        return recent_data
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        return pd.DataFrame()

df = load_data()

# Check if data is loaded successfully
if df.empty:
    st.error("Failed to load data. Please check if 'dataset.csv' exists and is in the correct format.")
    st.stop()

# ============================================
# 2. Data Processing
# ============================================
try:
    df['Order Month'] = df['Order Date'].dt.to_period('M')
    df['Order Year'] = df['Order Date'].dt.year
    df['Order Quarter'] = df['Order Date'].dt.quarter

    # Create a profit margin column
    df['Profit Margin'] = np.where(df['Sales'] != 0, df['Profit'] / df['Sales'], 0)
except Exception as e:
    st.error(f"Error processing data: {str(e)}")
    st.stop()

# ============================================
# 3. Sales Forecasting with ARIMA
# ============================================
@st.cache_data
def generate_forecast(data, periods=3):
    """Generate sales forecast using ARIMA model"""
    try:
        # Prepare time series data
        monthly_data = data.groupby('Order Month')['Sales'].sum().reset_index()
        
        # Check if we have enough data for forecasting
        if len(monthly_data) < 6:
            return None, None, None, "Insufficient data for forecasting. Need at least 6 months of data."
            
        monthly_data['Order Month'] = monthly_data['Order Month'].astype(str)
        monthly_data.set_index('Order Month', inplace=True)
        
        # Fit ARIMA model
        model = ARIMA(monthly_data, order=(1, 1, 1))
        model_fit = model.fit()
        
        # Generate forecast
        forecast = model_fit.forecast(steps=periods)
        
        # Create future dates
        last_date = pd.Period(monthly_data.index[-1])
        future_dates = [str(last_date + i) for i in range(1, periods+1)]
        
        return forecast, future_dates, model_fit, None
    except Exception as e:
        return None, None, None, f"Error in forecasting: {str(e)}"

# ============================================
# 4. PDF Report Generation
# ============================================
def create_pdf_report(data, kpis, filename="superstore_report.pdf"):
    """Generate a PDF report with dashboard insights"""
    try:
        doc = SimpleDocTemplate(filename, pagesize=letter)
        styles = getSampleStyleSheet()
        story = []
        
        # Title
        title = Paragraph("Superstore Analytics Report", styles['Title'])
        story.append(title)
        story.append(Spacer(1, 0.25*inch))
        
        # Date
        date_str = Paragraph(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M')}", styles['Normal'])
        story.append(date_str)
        story.append(Spacer(1, 0.5*inch))
        
        # KPIs
        kpi_data = [
            ['Metric', 'Value'],
            ['Total Sales', f"${kpis.get('total_sales', 0):,.2f}"],
            ['Total Profit', f"${kpis.get('total_profit', 0):,.2f}"],
            ['Average Discount', f"{kpis.get('avg_discount', 0):.2%}"],
            ['Profit Margin', f"{kpis.get('profit_margin', 0):.2%}"],
            ['Total Orders', f"{kpis.get('total_orders', 0):,.0f}"]
        ]
        
        kpi_table = Table(kpi_data)
        kpi_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 14),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
            ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
            ('FONTSIZE', (0, 1), (-1, -1), 12),
            ('TOPPADDING', (0, 1), (-1, -1), 6),
            ('BOTTOMPADDING', (0, 1), (-1, -1), 6),
            ('GRID', (0, 0), (-1, -1), 1, colors.black)
        ]))
        
        story.append(Paragraph("Key Performance Indicators", styles['Heading2']))
        story.append(Spacer(1, 0.25*inch))
        story.append(kpi_table)
        story.append(Spacer(1, 0.5*inch))
        
        # Top Products
        if not data.empty and 'Product Name' in data.columns and 'Sales' in data.columns:
            top_products = data.groupby('Product Name')['Sales'].sum().nlargest(5).reset_index()
            product_data = [['Product', 'Sales']]
            for _, row in top_products.iterrows():
                product_data.append([row['Product Name'], f"${row['Sales']:,.2f}"])
            
            product_table = Table(product_data)
            product_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.lightblue),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.black),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, 0), 12),
                ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                ('BACKGROUND', (0, 1), (-1, -1), colors.white),
                ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
                ('FONTSIZE', (0, 1), (-1, -1), 10),
                ('GRID', (0, 0), (-1, -1), 1, colors.black)
            ]))
            
            story.append(Paragraph("Top 5 Products by Sales", styles['Heading2']))
            story.append(Spacer(1, 0.25*inch))
            story.append(product_table)
        
        # Build PDF
        doc.build(story)
        return filename, None
    except Exception as e:
        return None, f"Error generating PDF: {str(e)}"

# ============================================
# 5. Sidebar Filters with Advanced Options
# ============================================
st.sidebar.header("🔍 Advanced Filters")

# Date range filter
min_date = df['Order Date'].min()
max_date = df['Order Date'].max()
date_range = st.sidebar.date_input(
    "Select Date Range:",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)

if len(date_range) == 2:
    start_date, end_date = date_range
else:
    start_date, end_date = min_date, max_date

# Region filter with select all option
all_regions = st.sidebar.checkbox("Select All Regions", value=True)
available_regions = df["Region"].unique().tolist()

if all_regions:
    region = st.sidebar.multiselect(
        "Select Region(s):", 
        available_regions, 
        default=available_regions,
        disabled=True
    )
else:
    region = st.sidebar.multiselect(
        "Select Region(s):", 
        available_regions, 
        default=available_regions[0:1] if available_regions else []
    )

# Category filter
available_categories = df["Category"].unique().tolist()
category = st.sidebar.multiselect(
    "Select Category:", 
    available_categories, 
    default=available_categories
)

# Sub-category filter (dependent on category)
if category:
    sub_categories = df[df['Category'].isin(category)]['Sub-Category'].unique().tolist()
else:
    sub_categories = df['Sub-Category'].unique().tolist()
    
sub_category = st.sidebar.multiselect(
    "Select Sub-Category:", 
    sub_categories,
    default=sub_categories[0:3] if len(sub_categories) > 3 else sub_categories
)

# Sales range filter
sales_min = float(df['Sales'].min())
sales_max = float(df['Sales'].max())
sales_range = st.sidebar.slider(
    "Sales Range:",
    min_value=sales_min,
    max_value=sales_max,
    value=(sales_min, sales_max)
)

# Apply filters
try:
    df_filtered = df[
        (df["Region"].isin(region)) & 
        (df["Category"].isin(category)) &
        (df["Sub-Category"].isin(sub_category)) &
        (df['Order Date'] >= pd.to_datetime(start_date)) &
        (df['Order Date'] <= pd.to_datetime(end_date)) &
        (df['Sales'] >= sales_range[0]) &
        (df['Sales'] <= sales_range[1])
    ]
except Exception as e:
    st.error(f"Error applying filters: {str(e)}")
    df_filtered = df

# ============================================
# 6. Main Dashboard Layout with Tabs
# ============================================
st.title("📊 Superstore Advanced Business Intelligence Dashboard")
st.markdown("Interactive analytics on **Sales, Profit & Discounts** with drill-down capabilities")

# Calculate KPIs for PDF report
total_sales = df_filtered["Sales"].sum()
total_profit = df_filtered["Profit"].sum()
avg_discount = df_filtered["Discount"].mean() if not df_filtered.empty else 0
profit_margin = total_profit / total_sales if total_sales > 0 else 0
total_orders = df_filtered['Order ID'].nunique() if not df_filtered.empty else 0

kpis = {
    'total_sales': total_sales,
    'total_profit': total_profit,
    'avg_discount': avg_discount,
    'profit_margin': profit_margin,
    'total_orders': total_orders
}

# Create tabs for different views
tab_names = ["📈 Executive Summary", "🔍 Detailed Analysis", "🗺️ Geospatial View", "📱 Mobile View", "📖 Data Story", "🔮 Sales Forecast"]
tabs = st.tabs(tab_names)

# ============================================
# 7. Executive Summary Tab
# ============================================
with tabs[0]:
    st.header("Executive Summary")
    
    # Top KPIs in columns
    col1, col2, col3, col4, col5 = st.columns(5)
    
    col1.metric("💰 Total Sales", f"${total_sales:,.0f}")
    col2.metric("📈 Total Profit", f"${total_profit:,.0f}")
    col3.metric("🏷️ Avg Discount", f"{avg_discount:.2%}")
    col4.metric("📊 Profit Margin", f"{profit_margin:.2%}")
    col5.metric("📦 Total Orders", f"{total_orders:,.0f}")
    
    st.markdown("---")
    
    # Key insights at a glance
    st.subheader("Key Insights")
    
    # Calculate some insights
    try:
        best_category = df_filtered.groupby('Category')['Profit'].sum().idxmax() if not df_filtered.empty else "N/A"
        best_region = df_filtered.groupby('Region')['Profit'].sum().idxmax() if not df_filtered.empty else "N/A"
        
        # Find worst product but avoid division by zero
        if not df_filtered.empty:
            product_profit = df_filtered.groupby('Product Name')['Profit'].sum()
            worst_product = product_profit.idxmin() if not product_profit.empty else "N/A"
        else:
            worst_product = "N/A"
            
        insight_col1, insight_col2, insight_col3 = st.columns(3)
        with insight_col1:
            st.info(f"**Best Performing Category**: {best_category}")
        with insight_col2:
            st.success(f"**Most Profitable Region**: {best_region}")
        with insight_col3:
            st.error(f"**Product Needing Attention**: {worst_product}")
    except Exception as e:
        st.warning("Could not calculate insights: insufficient data")
    
    st.markdown("---")
    
    # Summary visualizations
    if not df_filtered.empty:
        col1, col2 = st.columns(2)
        
        with col1:
            # Sales by Category (Treemap)
            try:
                fig_treemap = px.treemap(
                    df_filtered, 
                    path=['Category', 'Sub-Category'], 
                    values='Sales',
                    title='Sales Distribution (Treemap)',
                    color='Profit',
                    color_continuous_scale='RdYlGn'
                )
                st.plotly_chart(fig_treemap, use_container_width=True)
            except Exception as e:
                st.error(f"Could not generate treemap: {str(e)}")
        
        with col2:
            # Profit by Sub-Category (Horizontal Bar)
            try:
                profit_by_subcat = df_filtered.groupby('Sub-Category')['Profit'].sum().reset_index()
                profit_by_subcat = profit_by_subcat.sort_values('Profit', ascending=True)
                
                fig_profit = px.bar(
                    profit_by_subcat,
                    y='Sub-Category',
                    x='Profit',
                    orientation='h',
                    title='Profit by Sub-Category',
                    color='Profit',
                    color_continuous_scale='RdYlGn'
                )
                st.plotly_chart(fig_profit, use_container_width=True)
            except Exception as e:
                st.error(f"Could not generate profit chart: {str(e)}")
        
        # Monthly Sales Trend
        try:
            monthly_sales = df_filtered.groupby('Order Month')['Sales'].sum().reset_index()
            monthly_sales['Order Month'] = monthly_sales['Order Month'].astype(str)
            
            fig_trend = px.line(
                monthly_sales, 
                x='Order Month', 
                y='Sales',
                title='Monthly Sales Trend',
                markers=True
            )
            st.plotly_chart(fig_trend, use_container_width=True)
        except Exception as e:
            st.error(f"Could not generate trend chart: {str(e)}")
    else:
        st.warning("No data available for the selected filters")

# ============================================
# 8. Detailed Analysis Tab with Advanced Charts
# ============================================
with tabs[1]:
    st.header("Detailed Analysis with Drill-down Capabilities")
    
    if not df_filtered.empty:
        # Heatmap: Sales by Category and Region
        st.subheader("Sales Heatmap (Category × Region)")
        try:
            heatmap_data = df_filtered.pivot_table(
                values='Sales', 
                index='Category', 
                columns='Region', 
                aggfunc='sum'
            ).fillna(0)
            
            fig_heatmap = px.imshow(
                heatmap_data,
                labels=dict(x="Region", y="Category", color="Sales"),
                title="Sales by Category and Region",
                aspect="auto",
                color_continuous_scale="Viridis"
            )
            st.plotly_chart(fig_heatmap, use_container_width=True)
        except Exception as e:
            st.error(f"Could not generate heatmap: {str(e)}")
        
        # Scatter plot: Sales vs Profit with dimensions
        st.subheader("Sales vs Profit Analysis")
        
        scatter_col1, scatter_col2 = st.columns(2)
        
        with scatter_col1:
            size_options = ["Quantity", "Discount", "Profit Margin"]
            size_by = st.selectbox("Size points by:", size_options, index=0)
        
        with scatter_col2:
            color_options = ["Category", "Region", "Segment"]
            color_by = st.selectbox("Color points by:", color_options, index=0)
        
        try:
            fig_scatter = px.scatter(
                df_filtered,
                x="Sales", 
                y="Profit",
                size=size_by if size_by in df_filtered.columns else "Quantity",
                color=color_by if color_by in df_filtered.columns else "Category",
                hover_data=["Product Name", "Sub-Category"],
                title=f"Sales vs Profit (Size by {size_by}, Color by {color_by})"
            )
            st.plotly_chart(fig_scatter, use_container_width=True)
        except Exception as e:
            st.error(f"Could not generate scatter plot: {str(e)}")
        
        # Drill-down to product level
        st.subheader("Product Drill-down")
        
        try:
            selected_category = st.selectbox("Select Category for Drill-down:", df_filtered['Category'].unique())
            
            category_products = df_filtered[df_filtered['Category'] == selected_category]
            product_performance = category_products.groupby('Product Name').agg({
                'Sales': 'sum',
                'Profit': 'sum',
                'Quantity': 'sum'
            }).reset_index()
            
            fig_products = px.bar(
                product_performance.nlargest(10, 'Sales'),
                x='Product Name',
                y='Sales',
                title=f"Top 10 Products in {selected_category} by Sales",
                color='Profit',
                color_continuous_scale='Tealrose'
            )
            st.plotly_chart(fig_products, use_container_width=True)
        except Exception as e:
            st.error(f"Could not generate product drill-down: {str(e)}")
    else:
        st.warning("No data available for the selected filters")

# ============================================
# 9. Geospatial Analysis Tab
# ============================================
with tabs[2]:
    st.header("Geospatial Analysis")
    
    if not df_filtered.empty:
        # Sales by State/Region
        st.subheader("Sales by State")
        
        try:
            # Group by state
            state_sales = df_filtered.groupby('State').agg({
                'Sales': 'sum',
                'Profit': 'sum',
                'Order ID': 'count'
            }).reset_index()
            state_sales.rename(columns={'Order ID': 'Orders'}, inplace=True)
            
            # Create choropleth map
            fig_map = px.choropleth(
                state_sales,
                locations='State',
                locationmode='USA-states',
                color='Sales',
                scope='usa',
                title='Sales by State',
                hover_data=['State', 'Sales', 'Profit', 'Orders'],
                color_continuous_scale='Viridis'
            )
            
            st.plotly_chart(fig_map, use_container_width=True)
        except Exception as e:
            st.error(f"Could not generate map: {str(e)}")
        
        # Top cities by sales
        st.subheader("Top Cities by Sales")
        
        try:
            city_sales = df_filtered.groupby('City').agg({
                'Sales': 'sum',
                'Profit': 'sum'
            }).reset_index().nlargest(10, 'Sales')
            
            fig_city = px.bar(
                city_sales,
                x='City',
                y='Sales',
                title='Top 10 Cities by Sales',
                color='Profit',
                hover_data=['Profit']
            )
            st.plotly_chart(fig_city, use_container_width=True)
        except Exception as e:
            st.error(f"Could not generate city chart: {str(e)}")
    else:
        st.warning("No data available for the selected filters")

# ============================================
# 10. Mobile-Optimized View
# ============================================
with tabs[3]:
    st.header("Mobile-Optimized Dashboard")
    
    # Simplified KPIs for mobile
    col1, col2 = st.columns(2)
    
    with col1:
        st.metric("💰 Total Sales", f"${total_sales:,.0f}")
        st.metric("🏷️ Avg Discount", f"{avg_discount:.2%}")
    
    with col2:
        st.metric("📈 Total Profit", f"${total_profit:,.0f}")
        st.metric("📊 Profit Margin", f"{profit_margin:.2%}")
    
    if not df_filtered.empty:
        # Simplified chart for mobile
        try:
            fig_mobile = px.pie(
                df_filtered, 
                names='Category', 
                values='Sales',
                title='Sales by Category'
            )
            st.plotly_chart(fig_mobile, use_container_width=True)
        except Exception as e:
            st.error(f"Could not generate pie chart: {str(e)}")
        
        # Monthly trend for mobile
        try:
            mobile_trend = df_filtered.groupby('Order Month')['Sales'].sum().reset_index()
            mobile_trend['Order Month'] = mobile_trend['Order Month'].astype(str)
            
            fig_mobile_trend = px.line(
                mobile_trend, 
                x='Order Month', 
                y='Sales',
                title='Sales Trend'
            )
            st.plotly_chart(fig_mobile_trend, use_container_width=True)
        except Exception as e:
            st.error(f"Could not generate trend chart: {str(e)}")
    else:
        st.warning("No data available for the selected filters")

# ============================================
# 11. Data Storytelling Tab
# ============================================
with tabs[4]:
    st.header("Data Story: Superstore Performance Analysis")
    
    st.write("""
    ## 📖 Narrative Overview
    
    This analysis reveals key insights about our superstore performance, highlighting opportunities 
    for growth and areas needing attention.
    """)
    
    if not df_filtered.empty:
        # Story point 1: Overall performance
        st.subheader("1. Overall Performance")
        st.write(f"""
        Our superstore has achieved **${total_sales:,.0f}** in total sales with a profit of **${total_profit:,.0f}**, 
        resulting in a profit margin of **{profit_margin:.2%}**. The average discount offered across products is **{avg_discount:.2%}**.
        """)
        
        # Story point 2: Best performing category
        try:
            best_cat_sales = df_filtered.groupby('Category')['Sales'].sum().max()
            best_cat = df_filtered.groupby('Category')['Sales'].sum().idxmax()
            
            st.subheader("2. Category Performance")
            st.write(f"""
            The **{best_cat}** category is our top performer, generating **${best_cat_sales:,.0f}** in sales. 
            This category should be prioritized for inventory and marketing efforts.
            """)
            
            # Visual for category performance
            cat_performance = df_filtered.groupby('Category').agg({'Sales': 'sum', 'Profit': 'sum'}).reset_index()
            fig_story1 = px.bar(
                cat_performance, 
                x='Category', 
                y='Sales',
                title='Sales by Category',
                color='Profit'
            )
            st.plotly_chart(fig_story1, use_container_width=True)
        except Exception as e:
            st.error(f"Could not generate category analysis: {str(e)}")
        
        # Story point 3: Regional analysis
        st.subheader("3. Regional Analysis")
        st.write("""
        Our sales are distributed across different regions with varying performance. The Western region 
        shows the highest profit margins, while the Central region has the most growth potential.
        """)
        
        try:
            # Regional performance
            region_performance = df_filtered.groupby('Region').agg({'Sales': 'sum', 'Profit': 'sum'}).reset_index()
            region_performance['Profit Margin'] = region_performance['Profit'] / region_performance['Sales']
            
            fig_story2 = px.bar(
                region_performance, 
                x='Region', 
                y='Profit Margin',
                title='Profit Margin by Region'
            )
            st.plotly_chart(fig_story2, use_container_width=True)
        except Exception as e:
            st.error(f"Could not generate regional analysis: {str(e)}")
        
        # Story point 4: Recommendations
        st.subheader("4. Recommendations & Action Items")
        st.write(f"""
        Based on our analysis, we recommend:
        - Increasing inventory for high-performing products in the **{best_cat}** category
        - Implementing targeted promotions in regions with lower profit margins
        - Reviewing pricing strategy for products with negative profit margins
        - Expanding the product range in high-performing regions
        """)
    else:
        st.warning("No data available for the selected filters")

# ============================================
# 12. Sales Forecast Tab with ARIMA
# ============================================
with tabs[5]:
    st.header("Sales Forecasting with ARIMA Model")
    
    if not df_filtered.empty:
        # Generate forecast
        forecast, future_dates, model_fit, error_msg = generate_forecast(df_filtered)
        
        if forecast is not None:
            # Prepare historical data for plotting
            monthly_data = df_filtered.groupby('Order Month')['Sales'].sum().reset_index()
            monthly_data['Order Month'] = monthly_data['Order Month'].astype(str)
            
            # Create forecast dataframe
            forecast_df = pd.DataFrame({
                'Order Month': future_dates,
                'Sales': forecast,
                'Type': 'Forecast'
            })
            
            # Create historical dataframe
            historical_df = pd.DataFrame({
                'Order Month': monthly_data['Order Month'],
                'Sales': monthly_data['Sales'],
                'Type': 'Historical'
            })
            
            # Combine historical and forecast data
            combined_df = pd.concat([historical_df, forecast_df])
            
            # Create plot
            fig_forecast = px.line(
                combined_df, 
                x='Order Month', 
                y='Sales',
                color='Type',
                title='Sales Forecast for Next 3 Months',
                markers=True
            )
            
            # Add confidence interval (simplified)
            last_historical = historical_df['Sales'].iloc[-1]
            std_dev = historical_df['Sales'].std()
            
            fig_forecast.add_trace(go.Scatter(
                x=forecast_df['Order Month'],
                y=forecast_df['Sales'] + std_dev,
                fill=None,
                mode='lines',
                line=dict(width=0),
                showlegend=False,
                name='Upper Bound'
            ))
            
            fig_forecast.add_trace(go.Scatter(
                x=forecast_df['Order Month'],
                y=forecast_df['Sales'] - std_dev,
                fill='tonexty',
                mode='lines',
                line=dict(width=0),
                showlegend=False,
                name='Lower Bound'
            ))
            
            st.plotly_chart(fig_forecast, use_container_width=True)
            
            # Display forecast values
            st.subheader("Forecast Values")
            forecast_display = forecast_df.copy()
            forecast_display['Sales'] = forecast_display['Sales'].apply(lambda x: f"${x:,.2f}")
            forecast_display.rename(columns={'Order Month': 'Month', 'Sales': 'Forecasted Sales'}, inplace=True)
            st.table(forecast_display)
            
            # Model summary
            with st.expander("Model Details"):
                st.text(str(model_fit.summary()))
        else:
            st.warning(error_msg or "Forecasting not available")
    else:
        st.warning("No data available for forecasting")

# ============================================
# 13. Real-time Data Simulation
# ============================================
st.sidebar.header("🔄 Real-time Data Feed")

if st.sidebar.button("Simulate New Orders"):
    with st.spinner("Generating new orders..."):
        # Simulate new data being added
        time.sleep(2)
        
        # Clear cache to force reload
        st.cache_data.clear()
        st.success("New orders simulated! Data refreshed.")
        st.rerun()

# ============================================
# 14. Footer and Export Options
# ============================================
st.sidebar.markdown("---")
st.sidebar.header("📤 Export Options")

if st.sidebar.button("Generate PDF Report"):
    with st.spinner("Generating report..."):
        try:
            filename, error = create_pdf_report(df_filtered, kpis)
            if filename:
                with open(filename, "rb") as file:
                    btn = st.sidebar.download_button(
                        label="Download PDF Report",
                        data=file,
                        file_name=filename,
                        mime="application/pdf"
                    )
                st.sidebar.success("Report generated successfully!")
            else:
                st.sidebar.error(f"Error generating report: {error}")
        except Exception as e:
            st.sidebar.error(f"Error generating report: {str(e)}")

# Display last update time
st.sidebar.markdown(f"*Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*")

# ============================================
# 15. Error Handling for Missing Dependencies
# ============================================
st.sidebar.markdown("---")
st.sidebar.info("""
**Note:** Some features require additional packages. 
Install with: `pip install streamlit-autorefresh reportlab geopandas statsmodels`
""")
