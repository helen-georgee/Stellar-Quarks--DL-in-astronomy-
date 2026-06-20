import express from "express";
import bodyParser from "body-parser";
import multer from "multer";
import path from "path";
import fs from "fs";
import { spawn } from "child_process";
import csv from "csv-parser";
import { fileURLToPath } from 'url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const app = express();
const port = 3000;

// ========== PYTHON PATH CONFIGURATION ==========
// Get the correct Python path from virtual environment
function getPythonPath() {
  const isWindows = process.platform === 'win32';
  if (isWindows) {
    // Windows: nasa\Scripts\python.exe
    return path.join(__dirname, 'nasa', 'Scripts', 'python.exe');
  } else {
    // Linux/Mac: nasa/bin/python
    return path.join(__dirname, 'nasa', 'bin', 'python');
  }
}

const PYTHON_PATH = getPythonPath();

// Verify Python path exists on startup
if (!fs.existsSync(PYTHON_PATH)) {
  console.error(`❌ ERROR: Python interpreter not found at: ${PYTHON_PATH}`);
  console.error(`Please ensure your virtual environment is set up correctly.`);
  console.error(`Run: python -m venv nasa`);
  console.error(`Then activate and install: pip install pandas numpy tensorflow scikit-learn joblib lightgbm xgboost`);
} else {
  console.log(`✓ Python interpreter found: ${PYTHON_PATH}`);
}
// ===============================================

// Middleware
app.use(bodyParser.urlencoded({ extended: true }));
app.use(bodyParser.json());

// Serve static files (for nasa.html and other assets)
app.use(express.static("public"));
app.use(express.static(__dirname)); // This allows nasa.html to be served from root

// Configure multer for file uploads
const storage = multer.diskStorage({
  destination: (req, file, cb) => {
    const uploadDir = 'uploads/';
    if (!fs.existsSync(uploadDir)) {
      fs.mkdirSync(uploadDir, { recursive: true });
    }
    cb(null, uploadDir);
  },
  filename: (req, file, cb) => {
    const timestamp = Date.now();
    const originalName = file.originalname.replace(/[^a-zA-Z0-9.-]/g, '_');
    cb(null, `${timestamp}-${originalName}`);
  }
});

const upload = multer({
  storage: storage,
  limits: {
    fileSize: 100 * 1024 * 1024, // 100MB limit
  },
  fileFilter: (req, file, cb) => {
    if (file.mimetype === 'text/csv' || file.originalname.endsWith('.csv')) {
      cb(null, true);
    } else {
      cb(new Error('Only CSV files are allowed!'), false);
    }
  }
});

// Model configurations
// ADD THIS TO YOUR EXISTING server.js
// Replace the MODEL_CONFIGS section with this updated version:

const MODEL_CONFIGS = {
  kepler: {
    name: "Kepler Deep Archive Mining",
    description: "4-year precision data optimized for small Earth-like planets with long periods",
    architectures: {
      ensemble: {
        name: "Ensemble Model",
        modelPath: "python_scripts/models/kepler_improved_ensemble",
        preprocessingPath: "python_scripts/models/kepler_improved_ensemble_ensemble.pkl",
        performance: { accuracy: 82.1, f1: 85.2, auc: 91.8, recall: 94.2 },
        description: "Combines multiple models for maximum accuracy"
      }
    },
    pythonScript: "python_scripts/kepler_predict.py",
    researcherScript: "python_scripts/kepler_researcher.py",
    trainingScript: "python_scripts/kepler_train.py",
    features: [
      'koi_period', 'koi_prad', 'koi_sma', 'koi_incl', 'koi_teq', 
      'koi_insol', 'koi_duration', 'koi_depth', 'koi_ror', 'koi_impact', 
      'koi_dor', 'koi_model_snr', 'koi_num_transits', 'koi_max_mult_ev',
      'koi_steff', 'koi_slogg', 'koi_smet', 'koi_srad', 'koi_smass', 
      'koi_kepmag', 'koi_bin_oedp_sig'
    ],
    specialty: "Long-period planets, Earth-size detection"
  },
  tess: {
    name: "TESS Real-time Processing",
    description: "27-day sector data optimized for bright stars and short-period planets",
    architectures: {
      ensemble: {  // CHANGE "transformer" to "ensemble"
        name: "Ensemble Model",  // UPDATE
        modelPath: "python_scripts/models/tess_latest_models.json",  // UPDATE
        performance: { accuracy: 85.2, f1: 87.1, auc: 92.3, recall: 91.5 },  // UPDATE with your actual metrics from training
        description: "XGBoost + LightGBM + Deep MLP ensemble optimized for TESS"  // UPDATE
      }
    },
    pythonScript: "python_scripts/tess_predict.py",
    researcherScript: "python_scripts/tess_researcher.py",
    trainingScript: "python_scripts/tess.py",
    features: [  // ADD TESS features
      'pl_tranmid', 'pl_orbper', 'pl_trandurh', 'pl_trandep', 'pl_rade',
      'pl_insol', 'pl_eqt', 'st_tmag', 'st_dist', 'st_teff', 'st_logg', 'st_rad',
      'st_pmra', 'st_pmdec'
    ],
    specialty: "Real-time discovery, JWST follow-up candidates"
  },
  k2: {
    name: "K2 Campaign Analysis",
    description: "Robust handling of diverse stellar populations across 19 campaigns", 
    architectures: {
      ensemble: {
        name: "LightGBM Model",
        modelPath: "python_scripts/models/k2_best_model",
        preprocessingPath: "python_scripts/models/k2_best_model-scaler.pkl",
        performance: { accuracy: 79.2, f1: 82.1, auc: 88.5, recall: 88.7 },
        description: "Optimized LightGBM for K2 variable data quality"
      }
    },
    pythonScript: "python_scripts/k2_predict.py",
    researcherScript: "python_scripts/k2_researcher.py",
    trainingScript: "python_scripts/k2_train.py",
    features: null,
    specialty: "Variable data quality, diverse stellar types"
  }
};

// Statistics tracking
let MISSION_STATS = {
  kepler: { processed: 0, candidates: 0, confirmed: 0 },
  tess: { processed: 0, candidates: 0, confirmed: 0 },
  k2: { processed: 0, candidates: 0, confirmed: 0 }
};

// Job management
const TRAINING_JOBS = new Map();

// Load existing stats if available
try {
  const statsFile = path.join(__dirname, 'data', 'mission_stats.json');
  if (fs.existsSync(statsFile)) {
    MISSION_STATS = JSON.parse(fs.readFileSync(statsFile, 'utf8'));
  }
} catch (err) {
  console.log('No existing stats found, starting fresh');
}

// Helper function to save stats
function saveStats() {
  try {
    const statsDir = path.join(__dirname, 'data');
    if (!fs.existsSync(statsDir)) {
      fs.mkdirSync(statsDir, { recursive: true });
    }
    fs.writeFileSync(
      path.join(statsDir, 'mission_stats.json'), 
      JSON.stringify(MISSION_STATS, null, 2)
    );
  } catch (err) {
    console.error('Error saving stats:', err);
  }
}

// ROUTES

// Home route - serve nasa.html
app.get("/", (req, res) => {
  res.sendFile(path.join(__dirname, 'nasa.html'));
});

// Single target prediction API with model selection
app.post("/api/predict/:mission", async (req, res) => {
  const mission = req.params.mission.toLowerCase();
  
  if (!MODEL_CONFIGS[mission]) {
    return res.status(400).json({
      success: false,
      error: "Invalid mission specified"
    });
  }

  try {
    const { features, architecture = 'feedforward' } = req.body;
    
    // Accept both array format and object format
    if (!features || (typeof features !== 'object')) {
      return res.status(400).json({
        success: false,
        error: "Features (array or object) is required"
      });
    }

    // Validate architecture
    if (!MODEL_CONFIGS[mission].architectures || !MODEL_CONFIGS[mission].architectures[architecture]) {
      return res.status(400).json({
        success: false,
        error: `Invalid architecture '${architecture}' for mission '${mission}'`
      });
    }

    // Convert array to object if needed
    let featuresObj = features;
    if (Array.isArray(features)) {
      featuresObj = {};
      MODEL_CONFIGS[mission].features.forEach((featureName, idx) => {
        featuresObj[featureName] = features[idx];
      });
    }

    // Validate feature count
    const providedFeatures = Object.keys(featuresObj).length;
    const expectedFeatures = MODEL_CONFIGS[mission].features.length;
    if (providedFeatures < expectedFeatures * 0.5) { // At least 50% of features
      return res.status(400).json({
        success: false,
        error: `Too few features provided. Expected ~${expectedFeatures}, got ${providedFeatures}`
      });
    }

    // Call Python prediction script
    const result = await runPythonPrediction(mission, featuresObj, architecture);
    
    // Update stats
    MISSION_STATS[mission].processed += 1;
    if (result.prediction === 1) {
      MISSION_STATS[mission].candidates += 1;
    }
    saveStats();

    res.json({
      success: true,
      mission: mission,
      architecture: architecture,
      result: result,
      timestamp: new Date().toISOString()
    });

  } catch (error) {
    console.error(`Prediction error for ${mission}:`, error);
    res.status(500).json({
      success: false,
      error: error.message
    });
  }
});



// Batch processing API - This is what the frontend uses
app.post("/api/batch/:mission", upload.single('csvFile'), async (req, res) => {
  const mission = req.params.mission.toLowerCase();
  
  if (!MODEL_CONFIGS[mission]) {
    return res.status(400).json({
      success: false,
      error: "Invalid mission specified"
    });
  }

  if (!req.file) {
    return res.status(400).json({
      success: false,
      error: "CSV file is required"
    });
  }

  try {
    const { architecture = 'ensemble' } = req.body;
    
    // Validate architecture
    if (!MODEL_CONFIGS[mission].architectures[architecture]) {
      return res.status(400).json({
        success: false,
        error: `Invalid architecture '${architecture}' for mission '${mission}'`
      });
    }

    console.log(`Processing batch for ${mission} with ${architecture} architecture`);

    // Process CSV file
    const csvData = await processCsvFile(req.file.path, MODEL_CONFIGS[mission].features);
    
    console.log(`Loaded ${csvData.length} rows from CSV`);

    // Run batch predictions with selected architecture
    const batchResults = await runBatchPredictions(mission, csvData, architecture);
    
    // Enhanced statistics calculation
    const candidates = batchResults.filter(r => r.prediction === 1 && !r.error);
    const falsePositives = batchResults.filter(r => r.prediction === 0 && !r.error);
    const errors = batchResults.filter(r => r.error);
    
    // Calculate detailed metrics
    const avgConfidence = candidates.length > 0 
      ? candidates.reduce((sum, r) => sum + r.confidence, 0) / candidates.length 
      : 0;
    
    const avgProbability = candidates.length > 0
      ? candidates.reduce((sum, r) => sum + r.probability, 0) / candidates.length
      : 0;
    
    const highConfidenceCount = candidates.filter(r => r.confidence > 0.9).length;
    const mediumConfidenceCount = candidates.filter(r => r.confidence >= 0.75 && r.confidence <= 0.9).length;
    const lowConfidenceCount = candidates.filter(r => r.confidence < 0.75).length;
    
    const highRiskCount = candidates.filter(r => r.risk_level === 'HIGH').length;
    const mediumRiskCount = candidates.filter(r => r.risk_level === 'MEDIUM').length;
    const lowRiskCount = candidates.filter(r => r.risk_level === 'LOW').length;
    
    const goodQualityCount = candidates.filter(r => r.data_quality === 'GOOD').length;
    const moderateQualityCount = candidates.filter(r => r.data_quality === 'MODERATE').length;
    const poorQualityCount = candidates.filter(r => r.data_quality === 'POOR').length;
    
    // Update stats
    MISSION_STATS[mission].processed += batchResults.length;
    MISSION_STATS[mission].candidates += candidates.length;
    saveStats();

    // Clean up uploaded file
    fs.unlinkSync(req.file.path);

    res.json({
      success: true,
      mission: mission,
      architecture: architecture,
      totalProcessed: batchResults.length,
      candidates: candidates.length,
      falsePositives: falsePositives.length,
      errors: errors.length,
      statistics: {
        avgConfidence: avgConfidence,
        avgProbability: avgProbability,
        confidenceDistribution: {
          high: highConfidenceCount,
          medium: mediumConfidenceCount,
          low: lowConfidenceCount
        },
        riskDistribution: {
          high: highRiskCount,
          medium: mediumRiskCount,
          low: lowRiskCount
        },
        qualityDistribution: {
          good: goodQualityCount,
          moderate: moderateQualityCount,
          poor: poorQualityCount
        }
      },
      results: batchResults,
      timestamp: new Date().toISOString()
    });

  } catch (error) {
    console.error(`Batch processing error for ${mission}:`, error);
    
    // Clean up file on error
    if (req.file && fs.existsSync(req.file.path)) {
      fs.unlinkSync(req.file.path);
    }

    res.status(500).json({
      success: false,
      error: error.message
    });
  }
});




// ADD THESE NEW ROUTES TO YOUR EXISTING server.js
// Place them AFTER the existing /api/batch/:mission route

// ============================================================
// RESEARCHER MODE ENDPOINTS
// ============================================================

// Get model statistics and architecture details
app.get("/api/researcher/model-stats/:mission", async (req, res) => {
  const mission = req.params.mission.toLowerCase();
  
  if (!MODEL_CONFIGS[mission]) {
    return res.status(400).json({
      success: false,
      error: "Invalid mission specified"
    });
  }

  try {
    console.log(`Fetching model stats for ${mission}`);
    
    const pythonScript = `python_scripts/${mission}_researcher.py`;
    
    // Check if researcher script exists
    if (!fs.existsSync(pythonScript)) {
      return res.status(404).json({
        success: false,
        error: `Researcher tools not available for ${mission} mission`
      });
    }

    const result = await runPythonCommand(pythonScript, ['model_stats']);
    
    res.json(result);

  } catch (error) {
    console.error(`Model stats error for ${mission}:`, error);
    res.status(500).json({
      success: false,
      error: error.message
    });
  }
});

// Get batch prediction statistics (enhanced analytics)
app.post("/api/researcher/batch-stats/:mission", async (req, res) => {
  const mission = req.params.mission.toLowerCase();
  
  if (!MODEL_CONFIGS[mission]) {
    return res.status(400).json({
      success: false,
      error: "Invalid mission specified"
    });
  }

  try {
    const { results } = req.body;
    
    if (!results || !Array.isArray(results)) {
      return res.status(400).json({
        success: false,
        error: "Results array is required"
      });
    }

    console.log(`Calculating batch statistics for ${mission} (${results.length} results)`);
    
    const pythonScript = `python_scripts/${mission}_researcher.py`;
    
    const stats = await runPythonCommand(pythonScript, ['batch_stats', JSON.stringify(results)]);
    
    res.json(stats);

  } catch (error) {
    console.error(`Batch stats error for ${mission}:`, error);
    res.status(500).json({
      success: false,
      error: error.message
    });
  }
});

// Batch prediction with researcher analytics
app.post("/api/researcher/batch/:mission", upload.single('csvFile'), async (req, res) => {
  const mission = req.params.mission.toLowerCase();
  
  if (!MODEL_CONFIGS[mission]) {
    return res.status(400).json({
      success: false,
      error: "Invalid mission specified"
    });
  }

  if (!req.file) {
    return res.status(400).json({
      success: false,
      error: "CSV file is required"
    });
  }

  try {
    const { architecture = 'ensemble', include_analytics = 'true' } = req.body;
    
    console.log(`Researcher batch processing for ${mission}`);

    // Process CSV file
    const csvData = await processCsvFile(req.file.path, MODEL_CONFIGS[mission].features);
    
    console.log(`Loaded ${csvData.length} rows from CSV`);

    // Run batch predictions
    const batchResults = await runBatchPredictions(mission, csvData, architecture);
    
    // Basic statistics
    const candidates = batchResults.filter(r => r.prediction === 1 && !r.error);
    const falsePositives = batchResults.filter(r => r.prediction === 0 && !r.error);
    const errors = batchResults.filter(r => r.error);
    
    // Get enhanced analytics if requested
    let enhancedAnalytics = null;
    if (include_analytics === 'true') {
      try {
        const pythonScript = `python_scripts/${mission}_researcher.py`;
        if (fs.existsSync(pythonScript)) {
          enhancedAnalytics = await runPythonCommand(pythonScript, ['batch_stats', JSON.stringify(batchResults)]);
        }
      } catch (analyticsError) {
        console.warn('Enhanced analytics failed:', analyticsError.message);
      }
    }
    
    // Update mission stats
    MISSION_STATS[mission].processed += batchResults.length;
    MISSION_STATS[mission].candidates += candidates.length;
    saveStats();

    // Clean up uploaded file
    fs.unlinkSync(req.file.path);

    const response = {
      success: true,
      mission: mission,
      architecture: architecture,
      totalProcessed: batchResults.length,
      candidates: candidates.length,
      falsePositives: falsePositives.length,
      errors: errors.length,
      results: batchResults,
      timestamp: new Date().toISOString()
    };

    // Add enhanced analytics if available
    if (enhancedAnalytics && enhancedAnalytics.success) {
      response.analytics = enhancedAnalytics;
    }

    res.json(response);

  } catch (error) {
    console.error(`Researcher batch processing error for ${mission}:`, error);
    
    if (req.file && fs.existsSync(req.file.path)) {
      fs.unlinkSync(req.file.path);
    }

    res.status(500).json({
      success: false,
      error: error.message
    });
  }
});

// Validate training data before starting training job
app.post("/api/researcher/validate-training-data/:mission", upload.single('trainingData'), async (req, res) => {
  const mission = req.params.mission.toLowerCase();
  
  if (!MODEL_CONFIGS[mission]) {
    return res.status(400).json({
      success: false,
      error: "Invalid mission specified"
    });
  }

  if (!req.file) {
    return res.status(400).json({
      success: false,
      error: "Training data CSV file is required"
    });
  }

  try {
    console.log(`Validating training data for ${mission}`);
    
    // Read and validate CSV
    const csvData = await processCsvFile(req.file.path, MODEL_CONFIGS[mission].features);
    
    // Check for required columns
    const sampleRow = csvData[0]?.originalData || {};
    const hasLabels = 'koi_disposition' in sampleRow || 'is_planet' in sampleRow || 'label' in sampleRow;
    
    // Calculate feature coverage
    const requiredFeatures = MODEL_CONFIGS[mission].features;
    const featureCoverage = {};
    
    for (const feature of requiredFeatures) {
      const coverage = csvData.filter(row => {
        const val = row.originalData[feature];
        return val !== null && val !== undefined && val !== '' && !isNaN(val);
      }).length;
      
      featureCoverage[feature] = {
        coverage: coverage,
        percentage: (coverage / csvData.length) * 100
      };
    }
    
    // Identify issues
    const issues = [];
    const warnings = [];
    
    if (!hasLabels) {
      issues.push("Missing label column (koi_disposition, is_planet, or label)");
    }
    
    const lowCoverageFeatures = Object.entries(featureCoverage)
      .filter(([_, stats]) => stats.percentage < 30)
      .map(([feature, _]) => feature);
    
    if (lowCoverageFeatures.length > 0) {
      warnings.push(`${lowCoverageFeatures.length} features have <30% coverage: ${lowCoverageFeatures.slice(0, 3).join(', ')}...`);
    }
    
    if (csvData.length < 100) {
      warnings.push(`Small dataset (${csvData.length} rows) - may not be sufficient for training`);
    }
    
    // Clean up file
    fs.unlinkSync(req.file.path);
    
    res.json({
      success: true,
      validation: {
        totalRows: csvData.length,
        hasLabels: hasLabels,
        featureCount: requiredFeatures.length,
        featureCoverage: featureCoverage,
        issues: issues,
        warnings: warnings,
        canProceed: issues.length === 0
      }
    });

  } catch (error) {
    console.error(`Validation error for ${mission}:`, error);
    
    if (req.file && fs.existsSync(req.file.path)) {
      fs.unlinkSync(req.file.path);
    }

    res.status(500).json({
      success: false,
      error: error.message
    });
  }
});

// ============================================================
// HELPER FUNCTION FOR PYTHON RESEARCHER COMMANDS
// ============================================================

async function runPythonCommand(scriptPath, args) {
  return new Promise((resolve, reject) => {
    console.log(`Running Python script: ${scriptPath} with args:`, args);
    
    const python = spawn(PYTHON_PATH, [scriptPath, ...args]);
    
    let result = '';
    let error = '';

    python.stdout.on('data', (data) => {
      const output = data.toString();
      console.log(`Python stdout: ${output}`);
      result += output;
    });

    python.stderr.on('data', (data) => {
      const errorMsg = data.toString();
      console.error(`Python stderr: ${errorMsg}`);
      error += errorMsg;
    });

    python.on('close', (code) => {
      if (code !== 0) {
        reject(new Error(`Python script failed (code ${code}): ${error}`));
      } else {
        try {
          const parsed = JSON.parse(result.trim());
          resolve(parsed);
        } catch (e) {
          reject(new Error(`Failed to parse result: ${result}`));
        }
      }
    });

    setTimeout(() => {
      python.kill();
      reject(new Error('Python command timeout (60s exceeded)'));
    }, 60000);
  });
}




// Custom model training API
app.post("/api/train/:mission", upload.single('trainingData'), async (req, res) => {
  const mission = req.params.mission.toLowerCase();
  
  if (!MODEL_CONFIGS[mission]) {
    return res.status(400).json({
      success: false,
      error: "Invalid mission specified"
    });
  }

  if (!req.file) {
    return res.status(400).json({
      success: false,
      error: "Training data CSV file is required"
    });
  }

  try {
    const {
      architecture = 'feedforward',
      hyperparameters = '{}',
      validation_split = 0.2,
      cross_validation = false,
      model_name
    } = req.body;

    // Validate architecture
    if (!MODEL_CONFIGS[mission].architectures[architecture]) {
      return res.status(400).json({
        success: false,
        error: `Invalid architecture '${architecture}' for mission '${mission}'`
      });
    }

    console.log(`Starting training job for ${mission} with ${architecture}`);

    // Parse and validate hyperparameters
    const parsedHyperparams = JSON.parse(hyperparameters);

    // Start training process
    const trainingJob = await startTrainingJob({
      mission,
      architecture,
      dataPath: req.file.path,
      hyperparameters: parsedHyperparams,
      validationSplit: parseFloat(validation_split),
      crossValidation: cross_validation === 'true',
      modelName: model_name || `${mission}_${architecture}_${Date.now()}`
    });

    res.json({
      success: true,
      message: "Training job started",
      jobId: trainingJob.id,
      mission: mission,
      architecture: architecture,
      estimatedTime: trainingJob.estimatedTime,
      hyperparameters: parsedHyperparams,
      timestamp: new Date().toISOString()
    });

  } catch (error) {
    console.error(`Training error for ${mission}:`, error);
    
    // Clean up file on error
    if (req.file && fs.existsSync(req.file.path)) {
      fs.unlinkSync(req.file.path);
    }

    res.status(500).json({
      success: false,
      error: error.message
    });
  }
});

// Training job status API
app.get("/api/training/:jobId", (req, res) => {
  const jobId = req.params.jobId;
  const job = TRAINING_JOBS.get(jobId);

  if (!job) {
    return res.status(404).json({
      success: false,
      error: "Training job not found"
    });
  }

  res.json({
    success: true,
    job: {
      id: job.id,
      status: job.status,
      progress: job.progress,
      currentEpoch: job.currentEpoch,
      totalEpochs: job.totalEpochs,
      metrics: job.metrics,
      startTime: job.startTime,
      estimatedCompletion: job.estimatedCompletion,
      error: job.error
    }
  });
});

// Model status and health check
app.get("/api/status", (req, res) => {
  const modelStatus = {};
  
  for (const [mission, config] of Object.entries(MODEL_CONFIGS)) {
    modelStatus[mission] = {
      architectures: {}
    };
    
    if (config.architectures) {
      for (const [arch, archConfig] of Object.entries(config.architectures)) {
        modelStatus[mission].architectures[arch] = {
          modelExists: fs.existsSync(archConfig.modelPath),
          preprocessingExists: fs.existsSync(archConfig.preprocessingPath),
          ready: fs.existsSync(archConfig.modelPath) && fs.existsSync(archConfig.preprocessingPath),
          performance: archConfig.performance
        };
      }
    }
    
    modelStatus[mission].scriptExists = fs.existsSync(config.pythonScript);
    modelStatus[mission].trainingScriptExists = fs.existsSync(config.trainingScript || '');
  }

  res.json({
    success: true,
    timestamp: new Date().toISOString(),
    models: modelStatus,
    stats: MISSION_STATS,
    activeJobs: {
      training: TRAINING_JOBS.size
    }
  });
});

// HELPER FUNCTIONS

async function runPythonPrediction(mission, features, architecture = 'ensemble') {
  return new Promise((resolve, reject) => {
    const pythonScript = MODEL_CONFIGS[mission].pythonScript;
    
    console.log(`Running Python script: ${pythonScript} for ${mission}`);
    
    // ✓ FIXED: Pass model path for Kepler ensemble
    const args = mission === 'kepler' 
      ? [pythonScript, JSON.stringify(features), 'python_scripts/models/kepler_improved_ensemble']
      : mission === 'k2'
      ? [pythonScript, JSON.stringify(features), 'python_scripts/models/k2-best_model']
      : mission === 'tess'
      ? [pythonScript, JSON.stringify(features), 'python_scripts/models/tess_latest_models.json']
      : [pythonScript, JSON.stringify(features), architecture];
    
    // Use virtual environment Python
    const python = spawn(PYTHON_PATH, args);
    
    let result = '';
    let error = '';

    python.stdout.on('data', (data) => {
      const output = data.toString();
      console.log(`Python stdout: ${output}`);
      result += output;
    });

    python.stderr.on('data', (data) => {
      const errorMsg = data.toString();
      console.error(`Python stderr: ${errorMsg}`);
      error += errorMsg;
    });

    python.on('close', (code) => {
      if (code !== 0) {
        reject(new Error(`Python script failed (code ${code}): ${error}`));
      } else {
        try {
          const prediction = JSON.parse(result.trim());
          
          // NEW: Check for data quality errors
          if (!prediction.success && prediction.error_type === 'INSUFFICIENT_DATA_QUALITY') {
            console.warn(`[WARN] Data quality insufficient for prediction`);
          }
          
          resolve(prediction);
        } catch (e) {
          reject(new Error(`Failed to parse prediction result: ${result}`));
        }
      }
    });

    setTimeout(() => {
      python.kill();
      reject(new Error('Prediction timeout (30s exceeded)'));
    }, 30000);
  });
}

async function processCsvFile(filePath, expectedFeatures) {
  return new Promise((resolve, reject) => {
    const results = [];
    
    fs.createReadStream(filePath)
      .pipe(csv())
      .on('data', (data) => {
        // If expectedFeatures is null, use all columns
        if (expectedFeatures === null) {
          const featuresObj = {};
          for (const [key, value] of Object.entries(data)) {
            const parsed = parseFloat(value);
            featuresObj[key] = isNaN(parsed) ? value : parsed;
          }
          results.push({
            originalData: data,
            features: featuresObj
          });
        } else {
          // Original logic for specified features
          const featuresObj = {};
          expectedFeatures.forEach(feature => {
            const value = parseFloat(data[feature]);
            featuresObj[feature] = isNaN(value) ? null : value;
          });
          results.push({
            originalData: data,
            features: featuresObj
          });
        }
      })
      .on('end', () => {
        resolve(results);
      })
      .on('error', (error) => {
        reject(error);
      });
  });
}

async function runBatchPredictions(mission, csvData, architecture = 'ensemble') {
  const results = [];
  
  // Process in smaller batches to avoid overwhelming the system
  const batchSize = 50;
  for (let i = 0; i < csvData.length; i += batchSize) {
    const batch = csvData.slice(i, i + batchSize);
    
    console.log(`Processing batch ${Math.floor(i/batchSize) + 1}/${Math.ceil(csvData.length/batchSize)}`);
    
    for (const item of batch) {
      try {
        const prediction = await runPythonPrediction(mission, item.features, architecture);
        
        // NEW: Handle insufficient data quality gracefully
        if (!prediction.success && prediction.error_type === 'INSUFFICIENT_DATA_QUALITY') {
          results.push({
            ...item.originalData,
            error: prediction.error,
            error_type: 'INSUFFICIENT_DATA_QUALITY',
            prediction: null,
            recommendation: prediction.recommendation
          });
          console.log(`[SKIP] Row skipped due to insufficient data quality`);
        } else if (prediction.success) {
          results.push({
            ...item.originalData,
            prediction: prediction.prediction,
            probability: prediction.probability,
            confidence: prediction.confidence,
            classification: prediction.classification,
            risk_level: prediction.risk_level,
            data_quality: prediction.data_quality,
            optimal_threshold: prediction.optimal_threshold,
            individual_predictions: prediction.individual_predictions,
            ensemble_weights: prediction.ensemble_weights,
            interpretation: prediction.interpretation,
            model_type: prediction.model_type
          });
        } else {
          results.push({
            ...item.originalData,
            error: prediction.error,
            prediction: null
          });
        }
      } catch (error) {
        console.error(`Prediction failed for item:`, error.message);
        results.push({
          ...item.originalData,
          error: error.message,
          prediction: null
        });
      }
    }
  }
  
  return results;
}

async function startTrainingJob(config) {
  const jobId = `train_${Date.now()}_${Math.random().toString(36).substr(2, 9)}`;
  
  const job = {
    id: jobId,
    status: 'starting',
    progress: 0,
    currentEpoch: 0,
    totalEpochs: config.hyperparameters.epochs || 50,
    startTime: new Date().toISOString(),
    estimatedTime: estimateTrainingTime(config),
    mission: config.mission,
    architecture: config.architecture,
    metrics: {},
    error: null
  };

  TRAINING_JOBS.set(jobId, job);

  // Note: You'll need to implement the actual training script
  // For now, we'll just simulate it
  console.log(`Training job ${jobId} created (training script not implemented yet)`);

  return job;
}

function estimateTrainingTime(config) {
  const baseTime = {
    feedforward: 2,
    transformer: 5,
    ensemble: 8,
    cnn_lstm: 6
  };

  const epochs = config.hyperparameters.epochs || 50;
  const multiplier = config.crossValidation ? 5 : 1;
  
  return Math.round(baseTime[config.architecture] * epochs * multiplier);
}

// Error handling middleware
app.use((error, req, res, next) => {
  console.error('Server error:', error);
  
  if (error instanceof multer.MulterError) {
    if (error.code === 'LIMIT_FILE_SIZE') {
      return res.status(400).json({
        success: false,
        error: 'File too large. Maximum size is 100MB.'
      });
    }
  }
  
  res.status(500).json({
    success: false,
    error: 'Internal server error: ' + error.message
  });
});

// 404 handler
app.use((req, res) => {
  res.status(404).json({
    success: false,
    error: "404 - Endpoint not found"
  });
});

app.listen(port, () => {
  console.log(`🚀 ExoPlanet Hunter AI Server running on port ${port}`);
  console.log(`🔬 Available missions: ${Object.keys(MODEL_CONFIGS).join(', ')}`);
  console.log(`📊 Dashboard: http://localhost:${port}`);
  console.log(`📚 API Status: http://localhost:${port}/api/status`);
  console.log(`\nKey endpoints:`);
  console.log(`  POST /api/batch/:mission - Batch CSV prediction`);
  console.log(`  POST /api/train/:mission - Train custom model`);
  console.log(`  GET  /api/status - Check model status`);
});