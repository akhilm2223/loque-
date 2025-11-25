import { useState } from 'react'
import './OutfitRecommendations.css'

function OutfitRecommendations({ outfits, detectedImage }) {
  // Group looks by label type - show only first 2 of each category
  const groupedLooks = {}
  outfits?.looks?.forEach((look, idx) => {
    const label = look.label.toLowerCase().replace(/[_\s]+/g, '_')
    if (!groupedLooks[label]) {
      groupedLooks[label] = []
    }
    // Only keep first 2 looks per category
    if (groupedLooks[label].length < 2) {
      groupedLooks[label].push(look)
    }
  })

  // Create display categories (Casual, Outdoor, Active, Formal - 4 tabs)
  const categories = [
    { key: 'casual', label: 'Casual', looks: groupedLooks['casual'] || [] },
    { key: 'outdoor', label: 'Outdoor', looks: groupedLooks['outdoor'] || [] },
    { key: 'athleisure', label: 'Active', looks: groupedLooks['athleisure'] || groupedLooks['basic'] || [] },
    { key: 'smart_casual', label: 'Formal', looks: groupedLooks['smart_casual'] || [] }
  ].filter(cat => cat.looks.length > 0)

  const [selectedCategory, setSelectedCategory] = useState(0)
  const [selectedVariant, setSelectedVariant] = useState(0)

  if (!outfits || categories.length === 0) return null

  const currentCategory = categories[selectedCategory]
  const currentLook = currentCategory.looks[selectedVariant]
  const anchor = outfits.anchor_summary
  
  const hasMultipleVariants = currentCategory.looks.length > 1

  return (
    <div className="outfit-recommendations">
      <h2>OUTFITS</h2>
      
      {/* Anchor Summary */}
      <div className="anchor-summary">
        <h3>YOUR ITEM</h3>
        {detectedImage && (
          <div className="anchor-image-container">
            <img 
              src={`data:image/jpeg;base64,${detectedImage}`} 
              alt="Your uploaded item" 
              className="anchor-image"
            />
          </div>
        )}
        <div className="anchor-info">
          <span className="anchor-tag">{anchor.category}</span>
          <span className="anchor-tag">{anchor.color_family}</span>
          <span className="anchor-tag">{anchor.pattern}</span>
          <span className={`anchor-role ${anchor.role}`}>{anchor.role} piece</span>
        </div>
      </div>

          {/* Outfit Tabs */}
          <div className="outfit-tabs">
            {categories.map((cat, idx) => (
              <button
                key={cat.key}
                className={`outfit-tab ${selectedCategory === idx ? 'active' : ''}`}
                onClick={() => {
                  setSelectedCategory(idx)
                  setSelectedVariant(0)
                }}
              >
                <span className="tab-label">{cat.label}</span>
                {cat.looks.length > 1 && (
                  <span className="tab-count">{cat.looks.length} looks</span>
                )}
              </button>
            ))}
          </div>

          {/* Current Outfit */}
          <div className="outfit-content">
            <div className="outfit-header">
              <h3>{currentCategory.label.toUpperCase()}</h3>
              {hasMultipleVariants && (
                <div className="variant-nav">
                  <button 
                    className="variant-btn" 
                    onClick={() => setSelectedVariant(Math.max(0, selectedVariant - 1))}
                    disabled={selectedVariant === 0}
                  >
                    ‹
                  </button>
                  <span className="variant-indicator">{selectedVariant + 1}/{currentCategory.looks.length}</span>
                  <button 
                    className="variant-btn" 
                    onClick={() => setSelectedVariant(Math.min(currentCategory.looks.length - 1, selectedVariant + 1))}
                    disabled={selectedVariant === currentCategory.looks.length - 1}
                  >
                    ›
                  </button>
                </div>
              )}
            </div>

        {/* Color Palette */}
        <div className="color-palette">
          <h4>PALETTE</h4>
          <div className="palette-colors">
            {currentLook.palette.map((color, idx) => (
              <div key={idx} className="palette-item">
                <div className="palette-swatch" style={{ backgroundColor: color }}></div>
                <span className="palette-name">{color}</span>
              </div>
            ))}
          </div>
        </div>

            {/* Outfit Pieces - Single Box */}
            <div className="outfit-pieces">
              <h4>OUTFIT</h4>
              <div className="pieces-box">
                {currentLook.pieces.map((piece, idx) => (
                  <div key={idx} className="piece-row">
                    <span className="piece-slot-mini">{piece.slot}</span>
                    <div className="piece-info">
                      <span className="piece-name">{piece.reference?.title || piece.category}</span>
                      <div className="piece-mini-details">
                        <span className="mini-dot" style={{ backgroundColor: piece.color_family }}></span>
                        <span className="mini-text">{piece.color_family}</span>
                        <span className="mini-separator">•</span>
                        <span className="mini-text">{piece.pattern}</span>
                      </div>
                      
                      {/* Product Images from Dataset */}
                      {piece.matched_products && piece.matched_products.length > 0 && (
                        <div className="product-images">
                          {piece.matched_products.slice(0, 3).map((product, pidx) => (
                            <div key={pidx} className="product-card" title={product.name}>
                              <img 
                                src={`http://localhost:8000${product.image_url}`}
                                alt={product.name}
                                className="product-image"
                                loading="lazy"
                              />
                              <span className="product-name">{product.name.substring(0, 30)}...</span>
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                    {piece.suggestion_type === 'user_item' && (
                      <span className="your-badge">Yours</span>
                    )}
                  </div>
                ))}
              </div>
            </div>

      </div>

    </div>
  )
}

export default OutfitRecommendations

