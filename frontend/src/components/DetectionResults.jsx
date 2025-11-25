import './DetectionResults.css'

function DetectionResults({ results }) {
  const attrs = results.attributes || {}
  const detection = results.detection || {}
  const weather = results.weather || null

  return (
    <div className="detection-results">
      {/* Main Info - Category & Color Only */}
      <div className="main-info">
        <div className="info-box">
          <span className="box-label">CATEGORY</span>
          <span className="box-value">{attrs.category || 'Unknown'}</span>
          {attrs.confidence && (
            <span className="box-confidence">{(attrs.confidence * 100).toFixed(0)}%</span>
          )}
        </div>
        
        <div className="info-box">
          <span className="box-label">COLOR</span>
          <div className="color-display-compact">
            <span className="color-dot-large" style={{ backgroundColor: attrs.color }}></span>
            <span className="box-value">{attrs.color || 'Unknown'}</span>
          </div>
        </div>
      </div>

      {/* Weather Info - Always show with fallback */}
      {weather && (
        <div className="weather-info">
          <div className="weather-header">
            <span className="weather-icon">🌤️</span>
            <span className="weather-title">WEATHER & STYLING</span>
          </div>
          {weather.location?.city && weather.location.city !== 'Unknown' && (
            <div className="weather-location">
              <span className="weather-icon">📍</span>
              <span className="weather-city">{weather.location.city}</span>
            </div>
          )}
          <div className="weather-current">
            <span className="weather-icon">🌡️</span>
            <span className="weather-temp">{Math.round(weather.current?.temp_c || 20)}°C</span>
            <span className="weather-desc">{weather.current?.description || 'Moderate'}</span>
          </div>
          <div className="weather-styling">
            <span className="weather-styling-label">Recommended:</span>
            <div className="weather-layers">
              {weather.suggestions?.layers?.map((layer, idx) => (
                <span key={idx} className="layer-tag">{layer}</span>
              ))}
            </div>
          </div>
          <div className="weather-note">
            <span className="weather-icon">💡</span>
            <span className="weather-advice">{weather.suggestions?.advice || 'Outfits styled for current weather'}</span>
          </div>
        </div>
      )}

      {/* Detailed Info - Always Visible */}
      <div className="details-section">
        <div className="results-grid">
          {/* Color Analysis */}
          <div className="results-section">
            <h3>COLOR</h3>
            <div className="info-card">
              <div className="info-row">
                <span className="label">Primary Color:</span>
                <div className="color-info">
                  <span className="color-dot" style={{ backgroundColor: attrs.color }}></span>
                  <span className="value">{attrs.color || 'Unknown'}</span>
                </div>
              </div>
              {attrs.secondary_color && (
                <div className="info-row">
                  <span className="label">Secondary:</span>
                  <div className="color-info">
                    <span className="color-dot" style={{ backgroundColor: attrs.secondary_color }}></span>
                    <span className="value">{attrs.secondary_color}</span>
                  </div>
                </div>
              )}
              <div className="info-row">
                <span className="label">Brightness:</span>
                <span className="value">{attrs.brightness || 'Medium'}</span>
              </div>
            </div>
          </div>

          {/* Style Details */}
          <div className="results-section">
            <h3>STYLE</h3>
            <div className="info-card">
              <div className="info-row">
                <span className="label">Pattern:</span>
                <span className="value">{attrs.pattern || 'Unknown'}</span>
              </div>
              {attrs.pattern_detail && (
                <div className="info-row">
                  <span className="label">Detail:</span>
                  <span className="value pattern-detail">{attrs.pattern_detail}</span>
                </div>
              )}
              <div className="info-row">
                <span className="label">Fabric:</span>
                <span className="value">{attrs.fabric || 'Unknown'}</span>
              </div>
              <div className="info-row">
                <span className="label">Style:</span>
                <span className="value">{attrs.style || 'Casual'}</span>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}

export default DetectionResults

