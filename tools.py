"""
Tools for EcoHome Energy Advisor Agent
"""
import os
import math
import random
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, Any
from langchain_core.tools import tool
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from models.energy import DatabaseManager

# Initialize database manager
db_manager = DatabaseManager()

@tool
def get_weather_forecast(location: str, days: int = 3) -> Dict[str, Any]:
    """
    Get weather forecast for a specific location and number of days.
    
    Args:
        location (str): Location to get weather for (e.g., "San Francisco, CA")
        days (int): Number of days to forecast (1-7)
    
    Returns:
        Dict[str, Any]: Weather forecast data including temperature, conditions, and solar irradiance
        E.g:
        forecast = {
            "location": ...,
            "forecast_days": ...,
            "current": {
                "temperature_c": ...,
                "condition": random.choice(["sunny", "partly_cloudy", "cloudy"]),
                "humidity": ...,
                "wind_speed": ...
            },
            "hourly": [
                {
                    "hour": ..., # for hour in range(24)
                    "temperature_c": ...,
                    "condition": ...,
                    "solar_irradiance": ...,
                    "humidity": ...,
                    "wind_speed": ...
                },
            ]
        }
    """
    try:
        if not location or not location.strip():
            return {"error": "Location is required."}
        if days < 1 or days > 7:
            return {"error": "Days must be between 1 and 7."}

        now = datetime.now()
        # Seed by date + location for deterministic mock data day-to-day.
        seed_value = f"{location.lower().strip()}::{now.strftime('%Y-%m-%d')}::{days}"
        rng = random.Random(seed_value)

        month_baseline = {
            12: 13, 1: 12, 2: 14,
            3: 16, 4: 19, 5: 22,
            6: 26, 7: 29, 8: 29,
            9: 26, 10: 21, 11: 16
        }
        base_temp = month_baseline.get(now.month, 20) + rng.uniform(-1.5, 1.5)
        weather_conditions = ["sunny", "partly_cloudy", "cloudy", "rainy"]

        hourly = []
        daily_summary = []

        for day_index in range(days):
            day_date = (now + timedelta(days=day_index)).date()
            day_temp_values = []
            day_irr_values = []

            for hour in range(24):
                hour_angle = (hour - 6) / 12.0 * math.pi
                daylight_factor = max(0.0, math.sin(hour_angle))
                temperature_c = base_temp + 5 * math.sin((hour - 8) / 24.0 * 2 * math.pi) + rng.uniform(-1.2, 1.2)

                # Condition skewed by daylight for better solar realism.
                if daylight_factor > 0.5:
                    condition = rng.choices(
                        weather_conditions,
                        weights=[0.45, 0.30, 0.20, 0.05],
                        k=1
                    )[0]
                else:
                    condition = rng.choices(
                        weather_conditions,
                        weights=[0.20, 0.35, 0.35, 0.10],
                        k=1
                    )[0]

                irradiance_factor = {
                    "sunny": 1.0,
                    "partly_cloudy": 0.7,
                    "cloudy": 0.35,
                    "rainy": 0.15
                }[condition]
                solar_irradiance = max(0.0, daylight_factor * irradiance_factor * rng.uniform(650, 950))
                humidity = min(95, max(20, 65 - 25 * daylight_factor + rng.uniform(-8, 8)))
                wind_speed = max(0.2, rng.uniform(1.0, 7.5) + (0.5 if condition in {"cloudy", "rainy"} else 0.0))

                hourly.append({
                    "date": day_date.isoformat(),
                    "hour": hour,
                    "temperature_c": round(temperature_c, 1),
                    "condition": condition,
                    "solar_irradiance": round(solar_irradiance, 1),
                    "humidity": round(humidity, 1),
                    "wind_speed_mps": round(wind_speed, 1)
                })
                day_temp_values.append(temperature_c)
                day_irr_values.append(solar_irradiance)

            daily_summary.append({
                "date": day_date.isoformat(),
                "min_temp_c": round(min(day_temp_values), 1),
                "max_temp_c": round(max(day_temp_values), 1),
                "avg_solar_irradiance": round(sum(day_irr_values) / max(1, len(day_irr_values)), 1)
            })

        current_hour = now.hour
        current_entry = next(
            (
                item for item in hourly
                if item["date"] == now.date().isoformat() and item["hour"] == current_hour
            ),
            hourly[0]
        )

        return {
            "location": location.strip(),
            "generated_at": now.isoformat(),
            "forecast_days": days,
            "units": {
                "temperature": "celsius",
                "solar_irradiance": "W/m^2",
                "wind_speed": "m/s"
            },
            "current": {
                "temperature_c": current_entry["temperature_c"],
                "condition": current_entry["condition"],
                "humidity": current_entry["humidity"],
                "wind_speed_mps": current_entry["wind_speed_mps"],
                "solar_irradiance": current_entry["solar_irradiance"]
            },
            "daily_summary": daily_summary,
            "hourly": hourly
        }
    except Exception as e:
        return {"error": f"Failed to get weather forecast: {str(e)}"}

@tool
def get_electricity_prices(date: str = None) -> Dict[str, Any]:
    """
    Get electricity prices for a specific date or current day.
    
    Args:
        date (str): Date in YYYY-MM-DD format (defaults to today)
    
    Returns:
        Dict[str, Any]: Electricity pricing data with hourly rates 
        E.g: 
        prices = {
            "date": ...,
            "pricing_type": "time_of_use",
            "currency": "USD",
            "unit": "per_kWh",
            "hourly_rates": [
                {
                    "hour": .., # for hour in range(24)
                    "rate": ..,
                    "period": ..,
                    "demand_charge": ...
                }
            ]
        }
    """
    try:
        if date is None:
            target_date = datetime.now()
        else:
            target_date = datetime.strptime(date, "%Y-%m-%d")
        date_str = target_date.strftime("%Y-%m-%d")

        rng = random.Random(f"rates::{date_str}")
        is_weekend = target_date.weekday() >= 5

        base_rates = {
            "super_off_peak": 0.10,
            "off_peak": 0.14,
            "peak": 0.28
        }
        if is_weekend:
            base_rates = {key: round(value * 0.85, 4) for key, value in base_rates.items()}

        hourly_rates = []
        for hour in range(24):
            if 0 <= hour <= 5:
                period = "super_off_peak"
            elif 16 <= hour <= 20:
                period = "peak"
            else:
                period = "off_peak"

            rate = max(0.05, base_rates[period] + rng.uniform(-0.008, 0.008))
            demand_charge = 0.04 if period == "peak" else 0.0

            hourly_rates.append({
                "hour": hour,
                "rate": round(rate, 4),
                "period": period,
                "demand_charge": demand_charge,
                "effective_rate": round(rate + demand_charge, 4)
            })

        avg_rate = sum(item["effective_rate"] for item in hourly_rates) / len(hourly_rates)
        peak_hours = [item["hour"] for item in hourly_rates if item["period"] == "peak"]

        return {
            "date": date_str,
            "pricing_type": "time_of_use",
            "currency": "USD",
            "unit": "per_kWh",
            "is_weekend": is_weekend,
            "hourly_rates": hourly_rates,
            "summary": {
                "average_effective_rate": round(avg_rate, 4),
                "min_effective_rate": min(item["effective_rate"] for item in hourly_rates),
                "max_effective_rate": max(item["effective_rate"] for item in hourly_rates),
                "peak_hours": peak_hours
            }
        }
    except ValueError:
        return {"error": "Invalid date format. Expected YYYY-MM-DD."}
    except Exception as e:
        return {"error": f"Failed to get electricity prices: {str(e)}"}

@tool
def query_energy_usage(start_date: str, end_date: str, device_type: str = None) -> Dict[str, Any]:
    """
    Query energy usage data from the database for a specific date range.
    
    Args:
        start_date (str): Start date in YYYY-MM-DD format
        end_date (str): End date in YYYY-MM-DD format
        device_type (str): Optional device type filter (e.g., "EV", "HVAC", "appliance")
    
    Returns:
        Dict[str, Any]: Energy usage data with consumption details
    """
    try:
        start_dt = datetime.strptime(start_date, "%Y-%m-%d")
        end_dt = datetime.strptime(end_date, "%Y-%m-%d") + timedelta(days=1)
        
        records = db_manager.get_usage_by_date_range(start_dt, end_dt)
        
        if device_type:
            records = [r for r in records if r.device_type == device_type]
        
        usage_data = {
            "start_date": start_date,
            "end_date": end_date,
            "device_type": device_type,
            "total_records": len(records),
            "total_consumption_kwh": round(sum(r.consumption_kwh for r in records), 2),
            "total_cost_usd": round(sum(r.cost_usd or 0 for r in records), 2),
            "records": []
        }
        
        for record in records:
            usage_data["records"].append({
                "timestamp": record.timestamp.isoformat(),
                "consumption_kwh": record.consumption_kwh,
                "device_type": record.device_type,
                "device_name": record.device_name,
                "cost_usd": record.cost_usd
            })
        
        return usage_data
    except Exception as e:
        return {"error": f"Failed to query energy usage: {str(e)}"}

@tool
def query_solar_generation(start_date: str, end_date: str) -> Dict[str, Any]:
    """
    Query solar generation data from the database for a specific date range.
    
    Args:
        start_date (str): Start date in YYYY-MM-DD format
        end_date (str): End date in YYYY-MM-DD format
    
    Returns:
        Dict[str, Any]: Solar generation data with production details
    """
    try:
        start_dt = datetime.strptime(start_date, "%Y-%m-%d")
        end_dt = datetime.strptime(end_date, "%Y-%m-%d") + timedelta(days=1)
        
        records = db_manager.get_generation_by_date_range(start_dt, end_dt)
        
        generation_data = {
            "start_date": start_date,
            "end_date": end_date,
            "total_records": len(records),
            "total_generation_kwh": round(sum(r.generation_kwh for r in records), 2),
            "average_daily_generation": round(sum(r.generation_kwh for r in records) / max(1, (end_dt - start_dt).days), 2),
            "records": []
        }
        
        for record in records:
            generation_data["records"].append({
                "timestamp": record.timestamp.isoformat(),
                "generation_kwh": record.generation_kwh,
                "weather_condition": record.weather_condition,
                "temperature_c": record.temperature_c,
                "solar_irradiance": record.solar_irradiance
            })
        
        return generation_data
    except Exception as e:
        return {"error": f"Failed to query solar generation: {str(e)}"}

@tool
def get_recent_energy_summary(hours: int = 24) -> Dict[str, Any]:
    """
    Get a summary of recent energy usage and solar generation.
    
    Args:
        hours (int): Number of hours to look back (default 24)
    
    Returns:
        Dict[str, Any]: Summary of recent energy data
    """
    try:
        usage_records = db_manager.get_recent_usage(hours)
        generation_records = db_manager.get_recent_generation(hours)
        
        summary = {
            "time_period_hours": hours,
            "usage": {
                "total_consumption_kwh": round(sum(r.consumption_kwh for r in usage_records), 2),
                "total_cost_usd": round(sum(r.cost_usd or 0 for r in usage_records), 2),
                "device_breakdown": {}
            },
            "generation": {
                "total_generation_kwh": round(sum(r.generation_kwh for r in generation_records), 2),
                "average_weather": "sunny" if generation_records else "unknown"
            }
        }
        
        # Calculate device breakdown
        for record in usage_records:
            device = record.device_type or "unknown"
            if device not in summary["usage"]["device_breakdown"]:
                summary["usage"]["device_breakdown"][device] = {
                    "consumption_kwh": 0,
                    "cost_usd": 0,
                    "records": 0
                }
            summary["usage"]["device_breakdown"][device]["consumption_kwh"] += record.consumption_kwh
            summary["usage"]["device_breakdown"][device]["cost_usd"] += record.cost_usd or 0
            summary["usage"]["device_breakdown"][device]["records"] += 1
        
        # Round the breakdown values
        for device_data in summary["usage"]["device_breakdown"].values():
            device_data["consumption_kwh"] = round(device_data["consumption_kwh"], 2)
            device_data["cost_usd"] = round(device_data["cost_usd"], 2)
        
        return summary
    except Exception as e:
        return {"error": f"Failed to get recent energy summary: {str(e)}"}

@tool
def search_energy_tips(query: str, max_results: int = 5) -> Dict[str, Any]:
    """
    Search for energy-saving tips and best practices using RAG.
    
    Args:
        query (str): Search query for energy tips
        max_results (int): Maximum number of results to return
    
    Returns:
        Dict[str, Any]: Relevant energy tips and best practices
    """
    try:
        if not query or not query.strip():
            return {"error": "Query is required."}

        max_results = max(1, min(10, max_results))
        base_dir = Path(__file__).resolve().parent
        persist_directory = base_dir / "data" / "vectorstore"
        documents_directory = base_dir / "data" / "documents"

        persist_directory.mkdir(parents=True, exist_ok=True)

        api_key = os.getenv("VOCAREUM_API_KEY") or os.getenv("OPENAI_API_KEY")
        if not api_key:
            return {"error": "Missing VOCAREUM_API_KEY or OPENAI_API_KEY in environment."}

        base_url = os.getenv("OPENAI_BASE_URL")
        if not base_url and os.getenv("VOCAREUM_API_KEY"):
            base_url = "https://openai.vocareum.com/v1"

        embedding_kwargs = {"api_key": api_key}
        if base_url:
            embedding_kwargs["base_url"] = base_url

        embeddings = OpenAIEmbeddings(**embedding_kwargs)

        # Load and build vector store if first run.
        if not (persist_directory / "chroma.sqlite3").exists():
            document_paths = sorted(documents_directory.glob("*.txt"))
            if not document_paths:
                return {"error": "No knowledge documents found in data/documents."}

            documents = []
            for doc_path in document_paths:
                loader = TextLoader(str(doc_path))
                documents.extend(loader.load())

            text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
            splits = text_splitter.split_documents(documents)

            if not splits:
                return {"error": "No content chunks were created from knowledge documents."}

            vectorstore = Chroma.from_documents(
                documents=splits,
                embedding=embeddings,
                persist_directory=str(persist_directory)
            )
        else:
            vectorstore = Chroma(
                persist_directory=str(persist_directory),
                embedding_function=embeddings
            )
        
        # Search for relevant documents
        docs = vectorstore.similarity_search(query.strip(), k=max_results)
        
        results = {
            "query": query,
            "total_results": len(docs),
            "tips": []
        }
        
        for i, doc in enumerate(docs):
            results["tips"].append({
                "rank": i + 1,
                "content": doc.page_content,
                "source": doc.metadata.get("source", "unknown"),
                "relevance_score": "high" if i < 2 else "medium" if i < 4 else "low"
            })
        
        return results
    except Exception as e:
        return {"error": f"Failed to search energy tips: {str(e)}"}

@tool
def calculate_energy_savings(device_type: str, current_usage_kwh: float, 
                           optimized_usage_kwh: float, price_per_kwh: float = 0.12) -> Dict[str, Any]:
    """
    Calculate potential energy savings from optimization.
    
    Args:
        device_type (str): Type of device being optimized
        current_usage_kwh (float): Current energy usage in kWh
        optimized_usage_kwh (float): Optimized energy usage in kWh
        price_per_kwh (float): Price per kWh (default 0.12)
    
    Returns:
        Dict[str, Any]: Savings calculation results
    """
    savings_kwh = current_usage_kwh - optimized_usage_kwh
    savings_usd = savings_kwh * price_per_kwh
    savings_percentage = (savings_kwh / current_usage_kwh) * 100 if current_usage_kwh > 0 else 0
    
    return {
        "device_type": device_type,
        "current_usage_kwh": current_usage_kwh,
        "optimized_usage_kwh": optimized_usage_kwh,
        "savings_kwh": round(savings_kwh, 2),
        "savings_usd": round(savings_usd, 2),
        "savings_percentage": round(savings_percentage, 1),
        "price_per_kwh": price_per_kwh,
        "annual_savings_usd": round(savings_usd * 365, 2)
    }


TOOL_KIT = [
    get_weather_forecast,
    get_electricity_prices,
    query_energy_usage,
    query_solar_generation,
    get_recent_energy_summary,
    search_energy_tips,
    calculate_energy_savings
]
