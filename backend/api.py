#!/usr/bin/env python3
"""
Loque Fashion Detection API - FastAPI Backend
Handles image uploads and returns detection + outfit recommendations
"""

from fastapi import FastAPI, File, UploadFile, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import sys
import os
from pathlib import Path
import shutil
import json
from datetime import datetime
import uvicorn
import math

# Import from current directory (backend folder)
from fashion_detector import FashionDetector
from outfit_orchestrator import OutfitOrchestrator
from weather_service import WeatherService
from product_matcher import match_outfit_recommendations


# Helper function to clean NaN values from data
def clean_nan_values(obj):
    """Recursively replace NaN, inf, and -inf with None for JSON serialization."""
    if isinstance(obj, dict):
        return {k: clean_nan_values(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [clean_nan_values(item) for item in obj]
    elif isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    return obj


# Initialize FastAPI
app = FastAPI(
    title="Loque Fashion Detection API",
    description="AI-powered clothing detection and outfit generation",
    version="1.0.0"
)

# CORS configuration - allow frontend to connect (including network access)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://localhost:3000",
        "http://192.168.1.235:5173",  # Network access for phone
        "http://192.168.1.235:3000",
        "*"  # Allow all origins (for development)
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global instances (load once for performance)
detector = None
orchestrator = None
weather_service = None

@app.on_event("startup")
async def startup_event():
    """Initialize models on startup."""
    global detector, orchestrator, weather_service
    print("🎨 Initializing Loque Fashion Detection System...")
    detector = FashionDetector()
    orchestrator = OutfitOrchestrator()
    weather_service = WeatherService()
    print("✅ System ready!")

@app.get("/")
async def root():
    """API health check."""
    return {
        "status": "online",
        "service": "Loque Fashion Detection API",
        "version": "1.0.0",
        "endpoints": {
            "detect": "/api/detect",
            "health": "/health"
        }
    }

@app.get("/health")
async def health_check():
    """Detailed health check."""
    return {
        "status": "healthy",
        "detector_loaded": detector is not None,
        "orchestrator_loaded": orchestrator is not None,
        "timestamp": datetime.now().isoformat()
    }

@app.post("/api/detect")
async def detect_clothing(request: Request, file: UploadFile = File(...)):
    """
    Main endpoint: Upload image and get detection + outfit recommendations.
    
    Args:
        request: FastAPI request object (to get client IP)
        file: Image file (jpg, png, etc.)
    
    Returns:
        JSON with detection results and 6 outfit recommendations
    """
    if not detector:
        raise HTTPException(status_code=503, detail="Detection system not initialized")
    
    # Validate file type
    allowed_types = ["image/jpeg", "image/jpg", "image/png", "image/webp"]
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type. Allowed: {', '.join(allowed_types)}"
        )
    
    try:
        # Create temp directory
        temp_dir = Path("backend/temp")
        temp_dir.mkdir(exist_ok=True)
        
        # Save uploaded file temporarily
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        file_extension = Path(file.filename).suffix
        image_id = f"upload_{timestamp}"
        temp_path = temp_dir / f"{image_id}{file_extension}"
        
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        print(f"📸 Processing: {temp_path}")
        
        # Run detection
        results = detector.process_image(str(temp_path), output_dir="backend/temp/output")
        
        # Add image_id to results for multi-view generation
        results['image_id'] = image_id
        
        # DON'T clean up temp file - we need it for multi-view generation
        # temp_path.unlink(missing_ok=True)
        
        # Check if detection was successful
        if not results.get('success'):
            raise HTTPException(
                status_code=422,
                detail="Could not detect clothing in image"
            )
        
        # Fetch weather data based on user's location
        weather_data = None
        location_info = None
        if weather_service:
            try:
                print("🌤️  Fetching weather data...")
                # Get client IP (handle proxy headers)
                client_ip = request.client.host
                if request.headers.get("X-Forwarded-For"):
                    client_ip = request.headers["X-Forwarded-For"].split(",")[0].strip()
                
                weather_info = weather_service.get_weather_by_ip(None if client_ip == "127.0.0.1" else client_ip)
                weather_data = weather_info['weather']
                location_info = weather_info['location']
                
                weather_category = weather_service.get_weather_category(weather_data)
                outfit_suggestions = weather_service.get_outfit_suggestions(weather_data)
                
                print(f"   📍 {location_info['city']}, {location_info['country']}")
                print(f"   🌡️  {weather_data['temp_c']}°C - {weather_data['description']}")
                print(f"   👔 Weather type: {weather_category}")
                
                # Add to results for frontend display
                results['weather'] = {
                    'location': location_info,
                    'current': weather_data,
                    'category': weather_category,
                    'suggestions': outfit_suggestions
                }
            except Exception as e:
                print(f"  ⚠️  Weather fetch failed: {e}")
                # Always provide fallback weather data
                weather_data = {'temp_c': 20}
                weather_category = weather_service.get_weather_category(weather_data)
                outfit_suggestions = weather_service.get_outfit_suggestions(weather_data)
                results['weather'] = {
                    'location': {'city': 'Unknown', 'country': 'Unknown'},
                    'current': weather_data,
                    'category': weather_category,
                    'suggestions': outfit_suggestions
                }
        
        # Generate outfits if we have attributes
        if orchestrator and results.get('attributes'):
            print("🎨 Generating weather-appropriate outfits...")
            outfits = orchestrator.generate_outfits(
                anchor=results['attributes'],
                user={'body_shape': 'rectangle'},
                context={
                    'occasion': 'casual',
                    'dress_code': 'casual',
                    'weather': weather_data or {'temp_c': 20}
                }
            )
            
            # Match outfit recommendations to real products from dataset
            print("🔍 Finding matching products from dataset...")
            outfits = match_outfit_recommendations(outfits)
            
            results['outfits'] = outfits
        
        # Read output images as base64 for frontend
        output_dir = Path("backend/temp/output")
        if (output_dir / "detected_item.jpg").exists():
            import base64
            with open(output_dir / "detected_item.jpg", "rb") as img_file:
                results['detected_image_base64'] = base64.b64encode(img_file.read()).decode()
        
        if (output_dir / "annotated.jpg").exists():
            import base64
            with open(output_dir / "annotated.jpg", "rb") as img_file:
                results['annotated_image_base64'] = base64.b64encode(img_file.read()).decode()
        
        print("✅ Detection complete!")
        
        # Clean any NaN values before returning JSON
        results = clean_nan_values(results)
        
        return JSONResponse(content=results)
    
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/generate-outfits")
async def generate_outfits_only(request: dict):
    """
    Generate outfit recommendations from provided attributes.
    
    Args:
        request: JSON with anchor attributes and optional user/context
    
    Returns:
        6 outfit recommendations
    """
    if not orchestrator:
        raise HTTPException(status_code=503, detail="Outfit orchestrator not initialized")
    
    try:
        anchor = request.get('anchor', {})
        user = request.get('user', {'body_shape': 'rectangle'})
        context = request.get('context', {'occasion': 'casual', 'dress_code': 'casual'})
        
        outfits = orchestrator.generate_outfits(
            anchor=anchor,
            user=user,
            context=context
        )
        
        # Match outfit recommendations to real products from dataset
        outfits = match_outfit_recommendations(outfits)
        
        # Clean any NaN values before returning JSON
        outfits = clean_nan_values(outfits)
        
        return JSONResponse(content=outfits)
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/generate_multiview")
async def generate_multiview(request: Request):
    """
    Generate 7 angle views of a clothing item using Google Gemini 2.5 Flash.
    
    Request body:
    {
        "image_id": "upload_20251022_202611",
        "clothing_type": "hoodie",
        "description": "white solid hoodie",
        "gemini_api_key": "YOUR_API_KEY"
    }
    
    Returns:
    {
        "status": "success",
        "output_dir": "backend/temp/multiview/...",
        "views": ["front_left_45", "left", ...],
        "failed": []
    }
    """
    from generate_cloth_views import ClothingViewGenerator
    
    try:
        body = await request.json()
        image_id = body.get('image_id')
        clothing_type = body.get('clothing_type', 'T-Shirt')
        description = body.get('description', '')
        gemini_api_key = body.get('gemini_api_key')
        
        if not image_id:
            raise HTTPException(status_code=400, detail="image_id required")
        if not gemini_api_key:
            raise HTTPException(status_code=400, detail="gemini_api_key required")
        
        # Find the uploaded image
        temp_dir = Path("backend/temp")
        input_image = None
        for ext in ['.jpg', '.jpeg', '.png', '.webp']:
            potential_path = temp_dir / f"{image_id}{ext}"
            if potential_path.exists():
                input_image = str(potential_path)
                break
        
        if not input_image:
            raise HTTPException(status_code=404, detail=f"Image {image_id} not found")
        
        # Create output directory
        output_dir = temp_dir / "multiview" / image_id
        output_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"\n🎨 Generating multi-view images for {image_id}...")
        print(f"   Type: {clothing_type}")
        print(f"   Description: {description}")
        print(f"   Input image: {input_image}")
        print(f"   Output dir: {output_dir}")
        
        # Generate views with Vertex AI Imagen (Nano Banana)
        try:
            generator = ClothingViewGenerator(
                api_key=gemini_api_key,  # Not used but kept for compatibility
                output_dir=str(output_dir),
                max_retries=3
            )
            print("✅ Vertex AI Imagen generator initialized")
        except Exception as e:
            print(f"❌ Failed to initialize generator: {e}")
            import traceback
            traceback.print_exc()
            raise
        
        try:
            print("🔄 Starting Vertex AI multi-view generation...")
            print(f"    Using Imagen 3 (Nano Banana)")
            results = generator.generate_all_views(
                input_image=input_image,
                clothing_type=clothing_type,
                clothing_description=description
            )
            print(f"✅ View generation complete: {results}")
        except Exception as e:
            print(f"❌ Failed during view generation: {e}")
            import traceback
            traceback.print_exc()
            raise
        
        # Separate successful and failed views
        successful_views = [k for k, v in results.items() if v]
        failed_views = [k for k, v in results.items() if not v]
        
        return JSONResponse(content={
            "status": "success" if len(failed_views) == 0 else "partial",
            "output_dir": str(output_dir),
            "views": successful_views,
            "failed": failed_views,
            "total": len(results),
            "successful_count": len(successful_views)
        })
        
    except Exception as e:
        print(f"❌ Error in generate_multiview: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/multiview/{image_id}/{view_name}")
async def get_multiview_image(image_id: str, view_name: str):
    """
    Serve generated multi-view images.
    
    Args:
        image_id: Upload ID (e.g., upload_20251028_122045)
        view_name: View name (e.g., front_left_45, left, back, etc.)
    
    Example:
        GET /multiview/upload_20251028_122045/front_left_45.png
    """
    from fastapi.responses import FileResponse
    
    try:
        # Build path to multiview image
        multiview_dir = Path("backend/temp/multiview") / image_id
        image_path = multiview_dir / view_name
        
        # Add .png extension if not provided
        if not image_path.suffix:
            image_path = multiview_dir / f"{view_name}.png"
        
        if not image_path.exists():
            raise HTTPException(status_code=404, detail=f"Multi-view image not found: {view_name}")
        
        return FileResponse(
            str(image_path),
            media_type="image/png",
            headers={"Cache-Control": "public, max-age=3600"}
        )
    
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error serving multiview image {image_id}/{view_name}: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/dataset/images/{image_id}")
async def get_dataset_image(image_id: str):
    """
    Serve images from the dataset folder.
    
    Args:
        image_id: Image filename (with or without extension)
    
    Example:
        GET /dataset/images/12345.jpg
    """
    from fastapi.responses import FileResponse
    import pandas as pd
    
    try:
        # Remove extension if provided
        image_id = image_id.replace('.jpg', '').replace('.png', '').replace('.webp', '').replace('.avif', '').replace('.jpeg', '')
        
        # First, try to find the image path from the CSV
        csv_path = Path("fashion-dataset/styles.csv")
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            # Find the row with matching ID
            matching_row = df[df['id'] == int(image_id)]
            if not matching_row.empty and 'file_path' in matching_row.columns:
                file_path = str(matching_row.iloc[0]['file_path'])
                # Check if the file exists
                if Path(file_path).exists():
                    # Determine media type based on extension
                    ext = Path(file_path).suffix.lower()
                    media_types = {
                        '.jpg': 'image/jpeg',
                        '.jpeg': 'image/jpeg',
                        '.png': 'image/png',
                        '.webp': 'image/webp',
                        '.avif': 'image/avif'
                    }
                    media_type = media_types.get(ext, 'image/jpeg')
                    
                    return FileResponse(
                        file_path,
                        media_type=media_type,
                        headers={"Cache-Control": "public, max-age=86400"}
                    )
        
        # Fallback: Try multiple possible locations
        possible_paths = [
            Path(f"fashion-dataset/TSHIRTS_MEN/{image_id}.jpg"),
            Path(f"fashion-dataset/TSHIRTS_MEN/{image_id}.webp"),
            Path(f"fashion-dataset/jeans/{image_id}.jpg"),
            Path(f"fashion-dataset/jeans/{image_id}.jpeg"),
            Path(f"fashion-dataset/jeans/{image_id}.avif"),
            Path(f"fashion-dataset/jeans/{image_id}.webp"),
            Path(f"fashion-dataset/hoodies/{image_id}.webp"),
            Path(f"fashion-dataset/hoodies/{image_id}.jpg"),
            Path(f"fashion-dataset/shorts/{image_id}.jpg"),
            Path(f"fashion-dataset/shorts/{image_id}.webp"),
            Path(f"fashion-dataset/jackets_men/{image_id}.webp"),
            Path(f"fashion-dataset/jackets_men/{image_id}.avif"),
        ]
        
        image_path = None
        for path in possible_paths:
            if path.exists():
                image_path = path
                break
        
        if not image_path:
            raise HTTPException(status_code=404, detail=f"Image not found: {image_id}")
        
        # Determine media type
        ext = image_path.suffix.lower()
        media_types = {
            '.jpg': 'image/jpeg',
            '.jpeg': 'image/jpeg',
            '.png': 'image/png',
            '.webp': 'image/webp',
            '.avif': 'image/avif'
        }
        media_type = media_types.get(ext, 'image/jpeg')
        
        return FileResponse(
            str(image_path),
            media_type=media_type,
            headers={"Cache-Control": "public, max-age=86400"}  # Cache for 1 day
        )
    
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error serving image {image_id}: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    print("\n" + "="*60)
    print("🚀 Starting Loque Fashion Detection API Server")
    print("="*60)
    print("📍 API will be available at: http://localhost:8000")
    print("📚 API docs: http://localhost:8000/docs")
    print("🔧 Frontend should run on: http://localhost:5173")
    print("="*60 + "\n")
    
    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )

