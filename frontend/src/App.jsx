import { useState } from 'react'
import './App.css'
import ImageUpload from './components/ImageUpload'
import DetectionResults from './components/DetectionResults'
import OutfitRecommendations from './components/OutfitRecommendations'

function App() {
  const [results, setResults] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const [multiviewStatus, setMultiviewStatus] = useState(null)
  const [generatingViews, setGeneratingViews] = useState(false)

  const handleImageUpload = async (file) => {
    setLoading(true)
    setError(null)
    setResults(null)
    setMultiviewStatus(null)

    const formData = new FormData()
    formData.append('file', file)

    // Use environment variable or detect if on network
    const API_URL = import.meta.env.VITE_API_URL || 'http://192.168.1.235:8000'

    try {
      // Step 1: Detect clothing
      const response = await fetch(`${API_URL}/api/detect`, {
        method: 'POST',
        body: formData,
      })

      if (!response.ok) {
        throw new Error(`Detection failed: ${response.statusText}`)
      }

      const data = await response.json()
      console.log('✅ Detection complete:', data)
      
      // Extract category from nested structure
      const category = data.attributes?.category || data.category
      const color = data.attributes?.color || data.color
      const imageId = data.image_id
      
      console.log('   Category:', category)
      console.log('   Color:', color)
      console.log('   Image ID:', imageId)
      
      // Add flattened fields to results for easier access
      const resultsWithFlattened = {
        ...data,
        category: category,
        color: color,
        image_id: imageId
      }
      
      setResults(resultsWithFlattened)
      setLoading(false)

      // Step 2: Automatically generate multi-view images
      if (category && imageId) {
        console.log('🎨 Starting multi-view generation...')
        await generateMultiView(resultsWithFlattened, API_URL)
      } else {
        console.error('❌ Cannot generate multiview - missing data:', {
          category: category,
          image_id: imageId
        })
      }
    } catch (err) {
      setError(err.message)
      console.error('Error:', err)
      setLoading(false)
    }
  }

  const generateMultiView = async (detectionData, API_URL) => {
    setGeneratingViews(true)
    setMultiviewStatus({ status: 'generating', message: 'Generating 7 angle views...' })

    try {
      // Get Gemini API key from environment
      const geminiApiKey = import.meta.env.VITE_GEMINI_API_KEY
      
      if (!geminiApiKey) {
        throw new Error('VITE_GEMINI_API_KEY is not configured. Please add it to frontend/.env')
      }
      
      // Create description from detection results
      const description = `${detectionData.color || ''} ${detectionData.pattern || ''} ${detectionData.category || ''}`
      
      console.log('🎨 Generating multi-view images...')
      console.log('  Image ID:', detectionData.image_id)
      console.log('  Type:', detectionData.category)
      console.log('  Description:', description)

      // Add timeout to prevent infinite hanging
      const controller = new AbortController()
      const timeoutId = setTimeout(() => controller.abort(), 180000) // 3 minute timeout

      let response
      try {
        response = await fetch(`${API_URL}/api/generate_multiview`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            image_id: detectionData.image_id,
            clothing_type: detectionData.category,
            description: description,
            gemini_api_key: geminiApiKey
          }),
          signal: controller.signal
        })
        clearTimeout(timeoutId)
      } catch (err) {
        clearTimeout(timeoutId)
        if (err.name === 'AbortError') {
          throw new Error('Request timed out after 3 minutes')
        }
        throw err
      }

      if (!response.ok) {
        const errorText = await response.text()
        console.error('❌ Server error:', errorText)
        throw new Error(`Multi-view generation failed: ${response.statusText} - ${errorText}`)
      }

      const multiviewData = await response.json()
      console.log('✅ Multi-view generation complete:', multiviewData)
      
      setMultiviewStatus({
        status: 'success',
        message: `✅ Generated ${multiviewData.successful_count}/7 views`,
        data: multiviewData
      })

      // Update results with multi-view data
      setResults(prev => ({
        ...prev,
        multiview: multiviewData
      }))

    } catch (err) {
      console.error('❌ Multi-view generation error:', err)
      setMultiviewStatus({
        status: 'error',
        message: `⚠️ Failed to generate views: ${err.message}`
      })
    } finally {
      setGeneratingViews(false)
    }
  }

  return (
    <div className="app">
      <header className="app-header">
        <h1>LOQUE AI</h1>
      </header>

      <main className="app-main">
        <ImageUpload 
          onUpload={handleImageUpload} 
          loading={loading}
        />

        {error && (
          <div className="error-message">
            <div>
              <h3>ERROR</h3>
              <p>{error}</p>
              <small>Make sure backend is running on {import.meta.env.VITE_API_URL || 'http://192.168.1.235:8000'}</small>
            </div>
          </div>
        )}

        {loading && (
          <div className="loading-container">
            <div className="spinner"></div>
            <p>Analyzing</p>
            <small>This may take a moment</small>
          </div>
        )}

        {generatingViews && (
          <div className="loading-container multiview-loading">
            <div className="spinner"></div>
            <p>🎨 Generating 7 Angle Views</p>
            <small>Creating multi-view images for 3D reconstruction...</small>
            <small style={{ marginTop: '0.5rem', opacity: 0.7 }}>This takes 1-2 minutes</small>
          </div>
        )}

        {multiviewStatus && !generatingViews && (
          <div className={`multiview-status ${multiviewStatus.status}`}>
            <p>{multiviewStatus.message}</p>
            {multiviewStatus.data && (
              <small>
                Output: {multiviewStatus.data.output_dir}
              </small>
            )}
          </div>
        )}

        {results && !loading && (
          <div className="multiview-results">
            <div className="detected-item-info">
              <h2>YOUR ITEM</h2>
              {results.detected_image_base64 && (
                <img 
                  src={`data:image/jpeg;base64,${results.detected_image_base64}`} 
                  alt="Your uploaded item"
                  className="uploaded-item-image"
                />
              )}
              <div className="item-description">
                <span className="desc-text">{results.color} {results.category}</span>
              </div>
            </div>

            {results.multiview && results.multiview.views && (
              <div className="generated-views">
                <h2>7 ANGLE VIEWS</h2>
                <p className="views-subtitle">Generated for 3D reconstruction</p>
                
                <div className="views-grid">
                  {results.multiview.views.map((viewName) => (
                    <div key={viewName} className="view-card">
                      <img 
                        src={`http://localhost:8000/multiview/${results.image_id}/${viewName}.png`}
                        alt={viewName.replace(/_/g, ' ')}
                        className="view-image"
                      />
                      <p className="view-label">{viewName.replace(/_/g, ' ').toUpperCase()}</p>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}
      </main>

      <footer className="app-footer">
      </footer>
    </div>
  )
}

export default App
