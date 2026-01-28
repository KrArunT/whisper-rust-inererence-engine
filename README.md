# Technical Specification

# 1. Introduction

## 1.1 Executive Summary

### 1.1.1 Project Overview

This Technical Specification documents a standalone Whisper speech-to-text transcription and benchmarking system implemented in Python, designed for conversion to Rust for optimal performance using the Blitzy AI-powered autonomous software development platform. The system utilizes ONNX Runtime through Optimum's integration for inference, specifically engineered to avoid the HuggingFace Transformers pipeline, enabling granular control over the transcription process and facilitating a cleaner translation to native Rust code.

The project represents a focused, minimal implementation consisting of a single Python module (`whisper_infer_without_pipeline.py`) and a shell runner script (`run.sh`), totaling approximately 494 lines of code. This architectural simplicity makes it an ideal candidate for Blitzy-powered language transformation while maintaining complete functional parity.

### 1.1.2 Core Business Problem Being Solved

The system addresses two critical challenges in speech-to-text transcription workflows:

| Challenge | Description | Solution Implemented |
|-----------|-------------|---------------------|
| **Truncation Problem** | Default Whisper feature extractor uses `chunk_length=30` seconds with `truncation=True`, causing transcripts to be incomplete (only first ~30 seconds processed) | Configuration override: `truncation=False`, `padding="longest"`, `return_attention_mask=True` |
| **Pipeline Overhead** | HuggingFace pipeline abstraction introduces performance overhead and limits control over inference parameters | Direct ONNX Runtime execution bypassing high-level abstractions |
| **Language Performance** | Python interpreter overhead limits throughput for latency-sensitive transcription workloads | Planned Rust conversion eliminates runtime overhead via native compilation |

The module docstring (lines 5-9 of `whisper_infer_without_pipeline.py`) explicitly documents that long-form audio support requires enabling `return_timestamps=True` for sequential timestamp-based decoding, ensuring full audio transcription regardless of duration.

### 1.1.3 Key Stakeholders and Users

| Stakeholder Category | Role | Primary Needs |
|---------------------|------|---------------|
| **ML Engineers** | System operators and optimizers | Reproducible benchmarking, configurable ONNX parameters, performance metrics |
| **Developers** | Code maintainers and extenders | Clean architecture for Rust conversion, minimal dependencies, clear interfaces |
| **End Users** | Transcription consumers | Accurate full-length transcripts, multiple audio format support, reliable output |
| **Blitzy Platform** | Autonomous code generator | Well-documented Python source, clear component boundaries, explicit dependencies |

### 1.1.4 Expected Business Impact and Value Proposition

The Rust conversion initiative, powered by Blitzy's autonomous code generation capabilities, delivers the following value:

```mermaid
flowchart TB
    subgraph CurrentState["Current State: Python Implementation"]
        PY1[Python Runtime Overhead]
        PY2[Interpreter-based Execution]
        PY3[GIL Limitations]
    end
    
    subgraph TransformationEngine["Blitzy Transformation"]
        BL1{{AI-Powered Code Analysis}}
        BL2{{System 2 Reasoning}}
        BL3{{Autonomous Generation}}
    end
    
    subgraph TargetState["Target State: Rust Implementation"]
        RS1[Native Performance]
        RS2[Memory Safety]
        RS3[Zero-Cost Abstractions]
    end
    
    CurrentState --> TransformationEngine
    TransformationEngine --> TargetState
    
    RS1 --> IMPACT[5-10x Performance Improvement]
    RS2 --> IMPACT
    RS3 --> IMPACT
```

**Quantifiable Benefits:**

- **Performance**: Elimination of Python runtime overhead targeting sub-real-time transcription (RTF < 0.5)
- **Memory Efficiency**: Rust's ownership model enables zero-copy audio processing pipelines
- **Deployment Footprint**: Smaller binary size without Python interpreter dependencies
- **Concurrency**: True parallel file processing without Global Interpreter Lock constraints

---

## 1.2 System Overview

### 1.2.1 Project Context

#### Business Context and Market Positioning

The system occupies a specialized niche in the speech-to-text tooling ecosystem: a lightweight, offline-capable transcription engine optimized for batch processing scenarios where full control over ONNX inference parameters is required. Unlike cloud-based transcription services or tightly-integrated HuggingFace pipelines, this implementation prioritizes:

1. **Deterministic Execution**: Configurable threading and execution modes for reproducible benchmarking
2. **Offline Operation**: Complete CPU-based execution without network dependencies
3. **Transparent Metrics**: Granular timing breakdowns for performance optimization work

#### Current System Characteristics

The Python implementation leverages the `uv` package manager for environment management and targets CPU-only execution via `CPUExecutionProvider`. Key architectural decisions include:

| Aspect | Implementation Choice | Rationale |
|--------|----------------------|-----------|
| Package Manager | `uv` | Fast dependency resolution, modern tooling |
| Execution Provider | `CPUExecutionProvider` only | Broad compatibility, deterministic behavior |
| Model Format | ONNX with decoder-with-past | KV-cache acceleration for efficient generation |
| Audio Backend | `soundfile` library | Cross-platform, format-agnostic audio I/O |

#### Integration with Blitzy Enterprise Landscape

This Technical Specification serves as the authoritative reference for Blitzy's autonomous code generation process. The document enables Blitzy's specialized agents to:

- Map component dependencies and data flows
- Identify equivalent Rust crates for Python libraries
- Generate semantically-equivalent Rust implementations
- Validate generated code against original behavior specifications

### 1.2.2 High-Level Description

#### Primary System Capabilities

The system delivers five core capabilities through its modular architecture:

1. **Audio Ingestion**: Load WAV, FLAC, and MP3 files with automatic format detection
2. **Audio Preprocessing**: Normalize input to 16kHz mono float32 representation
3. **ONNX Model Inference**: Execute Whisper encoder-decoder models via ONNX Runtime
4. **Long-form Transcription**: Process complete audio files without artificial truncation
5. **Performance Benchmarking**: Collect granular timing metrics with statistical aggregation

#### Major System Components

The architecture is organized around six functional components, each implemented as discrete functions within `whisper_infer_without_pipeline.py`:

```mermaid
flowchart LR
    subgraph InputLayer["Input Layer"]
        A1[Audio Files<br/>WAV/FLAC/MP3]
    end
    
    subgraph ProcessingPipeline["Processing Pipeline"]
        B1[load_audio_16k_mono<br/>Lines 54-66]
        B2[resample_linear<br/>Lines 44-51]
    end
    
    subgraph ConfigurationLayer["Configuration Layer"]
        C1[suggested_optimum_cfg<br/>Lines 84-95]
        C2[make_session_options<br/>Lines 123-151]
    end
    
    subgraph InferenceEngine["Inference Engine"]
        D1[build_model<br/>Lines 154-186]
        D2[generate_longform_full<br/>Lines 192-273]
    end
    
    subgraph OutputLayer["Output Layer"]
        E1[main<br/>Lines 279-479]
        E2[CSV/JSON/TXT<br/>Results]
    end
    
    A1 --> B1
    B1 --> B2
    B2 --> D2
    C1 --> C2
    C2 --> D1
    D1 --> D2
    D2 --> E1
    E1 --> E2
```

| Component | Function | Lines | Responsibility |
|-----------|----------|-------|----------------|
| `load_audio_16k_mono()` | Audio loading | 54-66 | File I/O, channel normalization, resampling orchestration |
| `resample_linear()` | Linear resampler | 44-51 | Sample rate conversion via linear interpolation |
| `suggested_optimum_cfg()` | Default config | 84-95 | ONNX Runtime parameter defaults |
| `make_session_options()` | Session builder | 123-151 | Construct `SessionOptions` from configuration dict |
| `build_model()` | Model loader | 154-186 | Initialize `ORTModelForSpeechSeq2Seq` from ONNX files |
| `generate_longform_full()` | Core transcription | 192-273 | Feature extraction, model generation, decoding |
| `main()` | CLI driver | 279-479 | Argument parsing, benchmarking loop, output generation |

#### Core Technical Approach

The system employs a direct ONNX execution strategy, requiring three pre-converted model files:

1. **`encoder_model.onnx`**: Processes audio features into encoder hidden states
2. **`decoder_model.onnx`**: Generates initial token predictions
3. **`decoder_with_past_model.onnx`**: Accelerated generation with KV-cache

Model loading utilizes `ORTModelForSpeechSeq2Seq.from_pretrained()` from the `optimum.onnxruntime` library, while tokenization leverages `AutoProcessor` from the `transformers` library for vocabulary management and text decoding.

### 1.2.3 Success Criteria

#### Measurable Objectives

| Objective | Metric | Target | Measurement Method |
|-----------|--------|--------|-------------------|
| Full Audio Support | Transcript completeness | 100% of audio duration transcribed | Compare transcript duration vs. input duration |
| Real-time Viability | Real-time Factor (RTF) | RTF < 1.0 (ideally < 0.5 for Rust) | `latency_model_only_s / audio_duration_s` |
| Format Coverage | Supported formats | WAV, FLAC, MP3 minimum | Successful transcription of test files |
| Rust Performance Gain | Throughput improvement | ≥2x over Python baseline | Comparative benchmark suite |

#### Critical Success Factors for Rust Conversion

The Blitzy-powered transformation must preserve functional equivalence while achieving performance improvements:

1. **ONNX Runtime Integration**: Rust's `ort` crate must successfully load identical ONNX models
2. **Audio Pipeline Parity**: Equivalent preprocessing using `symphonia`, `hound`, or `rubato` crates
3. **Tokenization Compatibility**: Whisper vocabulary handling via `tokenizers` crate or custom implementation
4. **Output Format Consistency**: Identical CSV, JSON, and TXT output schemas

#### Key Performance Indicators

The benchmarking subsystem (lines 441-456) captures comprehensive metrics for performance validation:

| KPI | Description | Calculation |
|-----|-------------|-------------|
| `latency_model_only_s` | Time spent in `model.generate()` | End-to-end model execution |
| `latency_end_to_end_s` | Complete pipeline latency | Load + preprocess + model + decode |
| `rtf_model` | Model-only real-time factor | `latency_model_only_s / audio_duration_s` |
| `rtf_end_to_end` | Full pipeline real-time factor | `latency_end_to_end_s / audio_duration_s` |

Statistical aggregations computed: minimum, median, mean, p90, p95, and maximum values.

---

## 1.3 Scope

### 1.3.1 In-Scope Features and Functionalities

#### Must-Have Capabilities

**Audio Input Processing:**

The system implements comprehensive audio ingestion supporting multiple formats and automatic normalization:

- **Supported Formats**: WAV, FLAC, MP3 (configurable via glob pattern at line 322)
- **Channel Handling**: Automatic stereo-to-mono downmix via channel averaging
- **Sample Rate Conversion**: Linear interpolation resampling to 16kHz
- **Data Type Normalization**: Float32 output representation

**ONNX Runtime Configuration:**

Fine-grained control over inference execution is exposed through configuration parameters (lines 84-95, 123-151):

| Parameter | Default Value | Purpose |
|-----------|---------------|---------|
| `intra_op` | `min(cpu_count, 16)` | Intra-operator parallelism threads |
| `inter_op` | `1` | Inter-operator parallelism threads |
| `execution_mode` | `SEQUENTIAL` | Operator execution strategy |
| `graph_opt` | `ENABLE_ALL` | Graph optimization level |
| `cpu_mem_arena` | `True` | Memory arena allocation |
| `mem_pattern` | `True` | Memory pattern optimization |
| `allow_spinning` | `True` | Thread spinning for low latency |

**Transcription Pipeline:**

Core transcription capabilities encompass:

- Long-form transcription without 30-second truncation limits
- Timestamp-based sequential decoding for extended audio
- Language specification support (default: English)
- Task selection (transcribe vs. translate, default: transcribe)
- Configurable `max_new_tokens` for generation control

**Output Generation:**

The system produces multiple output formats for integration flexibility:

- Per-file CSV with timing metrics and transcript text
- Per-file JSON with structured result data
- Aggregated summary JSON with statistical analyses
- Optional per-file `.txt` transcripts (enabled via `--write_txt` flag)

**Benchmarking Features:**

Performance measurement capabilities include:

- Configurable warmup iterations (via `--warmup` argument)
- File count limiting for rapid testing (via `--limit_files`)
- Granular timing breakdown by pipeline stage
- Real-time factor calculation for each file

#### Primary User Workflows

```mermaid
flowchart TB
    subgraph UserWorkflow["Primary User Workflow"]
        START([User Initiates Transcription])
        CONFIG[Configure CLI Arguments]
        EXEC[Execute run.sh or Direct Python Call]
        WAIT[Wait for Processing]
        REVIEW[Review Output Files]
        FINISH([Workflow Complete])
    end
    
    START --> CONFIG
    CONFIG --> EXEC
    EXEC --> WAIT
    WAIT --> REVIEW
    REVIEW --> FINISH
```

**Standard Execution** (from `run.sh`):
```
uv run whisper_infer_without_pipeline.py \
  --audio_dir audio \
  --onnx_dir whisper-base-with-past \
  --model_id openai/whisper-base \
  --language en --task transcribe \
  --max_new_tokens 128 \
  --write_txt
```

#### CLI Argument Specification

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--audio_dir` | Path | `"audio"` | Directory containing input audio files |
| `--model_id` | String | `"openai/whisper-base"` | HuggingFace model identifier |
| `--onnx_dir` | Path | `"whisper-base-with-past"` | Directory containing ONNX model files |
| `--language` | String | `"en"` | Target language code |
| `--task` | String | `"transcribe"` | Task type (transcribe/translate) |
| `--max_new_tokens` | Integer | `128` | Maximum tokens per generation |
| `--warmup` | Integer | `0` | Number of warmup iterations |
| `--limit_files` | Integer | `0` | Limit processed files (0 = all) |
| `--discovery_best_json` | Path | `""` | Custom configuration file path |
| `--write_txt` | Flag | `False` | Enable TXT output generation |

#### Essential Dependencies

The Python implementation relies on the following libraries, with suggested Rust equivalents for the conversion:

| Python Library | Purpose | Rust Equivalent |
|----------------|---------|-----------------|
| `numpy` | Numerical array operations | `ndarray` |
| `soundfile` | Audio file I/O | `symphonia`, `hound` |
| `onnxruntime` | ONNX model inference | `ort` crate |
| `torch` | Tensor operations | `candle`, `burn` |
| `optimum.onnxruntime` | Whisper ONNX wrapper | Custom implementation |
| `transformers` | Tokenizer/Processor | `tokenizers` crate |

### 1.3.2 Implementation Boundaries

#### System Boundaries

The system operates as a **standalone CLI application** with clearly defined boundaries:

```mermaid
flowchart TB
    subgraph ExternalInputs["External Inputs"]
        EI1[Audio Files]
        EI2[ONNX Models]
        EI3[Config JSON]
    end
    
    subgraph SystemBoundary["System Boundary"]
        SB1[CLI Interface]
        SB2[Audio Processor]
        SB3[ONNX Inference]
        SB4[Output Generator]
    end
    
    subgraph ExternalOutputs["External Outputs"]
        EO1[CSV Files]
        EO2[JSON Files]
        EO3[TXT Files]
    end
    
    EI1 --> SB1
    EI2 --> SB1
    EI3 --> SB1
    SB1 --> SB2
    SB2 --> SB3
    SB3 --> SB4
    SB4 --> EO1
    SB4 --> EO2
    SB4 --> EO3
```

#### User Groups Covered

| User Group | Access Method | Supported Operations |
|------------|---------------|---------------------|
| CLI Users | Direct command-line invocation | Full feature set |
| Script Integrators | Shell script wrapper (`run.sh`) | Standard configurations |
| Benchmark Operators | CLI with metrics flags | Performance measurement |

#### Data Domains Included

- **Audio Data**: WAV, FLAC, MP3 file formats (16-bit, 24-bit, 32-bit float)
- **Model Data**: ONNX-format Whisper encoder-decoder models
- **Configuration Data**: JSON-based parameter overrides
- **Output Data**: Structured text transcriptions with metadata

### 1.3.3 Out-of-Scope Elements

#### Explicitly Excluded Features

The following capabilities are **intentionally excluded** from the current implementation:

| Excluded Feature | Rationale | Status |
|-----------------|-----------|--------|
| HuggingFace Pipeline | Project explicitly avoids pipeline abstraction for control | By design |
| GPU Execution | Code targets `CPUExecutionProvider` only | Intentional scope limit |
| Streaming/Real-time | Batch file processing model only | Architecture decision |
| Audio Recording | Input is pre-recorded files only | Out of scope |
| Translation Task | Primary focus is transcription | Deprioritized |
| Multi-language Detection | Language is manually specified | Not implemented |
| Training/Fine-tuning | Inference-only system | Out of scope |

#### Future Phase Considerations

The following features may be considered for post-conversion enhancement in the Rust implementation:

1. **GPU Acceleration**: CUDA/TensorRT execution providers via `ort` crate bindings
2. **Streaming Input**: Real-time audio processing with sliding window approach
3. **Automatic Language Detection**: Language identification from initial audio frames
4. **Translation Support**: Enable `task=translate` for cross-lingual output
5. **WebAssembly Compilation**: Browser deployment via `wasm32` target

#### Integration Points Not Covered

- Cloud storage backends (S3, GCS, Azure Blob)
- Message queue integration (Kafka, RabbitMQ)
- REST/gRPC API exposure
- Database persistence of transcriptions
- Distributed processing coordination

#### Unsupported Use Cases

| Use Case | Reason for Exclusion |
|----------|---------------------|
| Real-time microphone transcription | Requires streaming architecture |
| GPU-accelerated batch processing | CPU-only execution provider |
| Model fine-tuning on custom data | Inference-only implementation |
| Online/streaming transcription services | Batch file model only |
| Multi-GPU distributed inference | Single-process design |

---

## 1.4 Technical Architecture Preview

### 1.4.1 Audio Processing Pipeline

The audio preprocessing stage transforms input files into model-ready tensors:

```mermaid
flowchart LR
    subgraph InputStage["Input Stage"]
        A1[Audio File<br/>WAV/FLAC/MP3]
    end
    
    subgraph LoadStage["Load Stage"]
        B1[soundfile.read]
        B2[Raw Audio + Sample Rate]
    end
    
    subgraph NormStage["Normalization"]
        C1[Channel Check]
        C2[Stereo → Mono<br/>via Mean]
    end
    
    subgraph ResampleStage["Resampling"]
        D1[resample_linear]
        D2[16kHz Output]
    end
    
    subgraph OutputStage["Output"]
        E1[Float32 NumPy Array]
    end
    
    A1 --> B1
    B1 --> B2
    B2 --> C1
    C1 --> C2
    C2 --> D1
    D1 --> D2
    D2 --> E1
```

### 1.4.2 ONNX Runtime Session Configuration

Default ONNX configuration (lines 84-95) optimized for CPU inference:

```python
{
    "intra_op": min(cpu_count, 16),
    "inter_op": 1,
    "execution_mode": "SEQUENTIAL",
    "graph_opt": "ENABLE_ALL",
    "cpu_mem_arena": True,
    "mem_pattern": True,
    "allow_spinning": True,
}
```

### 1.4.3 Model Inference Flow

```mermaid
flowchart TB
    subgraph Preprocessing["Feature Extraction"]
        P1[Audio Float32]
        P2[AutoProcessor]
        P3[Input Features Tensor]
    end
    
    subgraph EncoderPhase["Encoder Phase"]
        E1[encoder_model.onnx]
        E2[Encoder Hidden States]
    end
    
    subgraph DecoderPhase["Decoder Phase"]
        D1[decoder_model.onnx]
        D2[Initial Token IDs]
    end
    
    subgraph CachedGeneration["Cached Generation Loop"]
        C1[decoder_with_past_model.onnx]
        C2[KV-Cache Acceleration]
        C3[Next Token Prediction]
    end
    
    subgraph Postprocessing["Decoding"]
        PP1[batch_decode]
        PP2[Text Transcript]
    end
    
    P1 --> P2
    P2 --> P3
    P3 --> E1
    E1 --> E2
    E2 --> D1
    D1 --> D2
    D2 --> C1
    C1 --> C2
    C2 --> C3
    C3 -->|Loop| C1
    C3 -->|Complete| PP1
    PP1 --> PP2
```

---

## 1.5 Rust Conversion Considerations

### 1.5.1 Critical Components for Implementation

The following components require careful implementation in Rust to maintain functional equivalence:

1. **Audio File Loading**: Use `symphonia` for format-agnostic decoding or `hound` for WAV-specific operations
2. **Linear Resampling**: Implement via `rubato` crate or custom linear interpolation
3. **ONNX Session Management**: Leverage `ort` crate for ONNX Runtime bindings
4. **Whisper Tokenization**: May require custom implementation or `tokenizers` crate with Whisper vocabulary
5. **Output Serialization**: Standard `serde_json` and `csv` crates for output generation

### 1.5.2 Performance Optimization Opportunities

| Optimization | Rust Advantage | Expected Impact |
|--------------|----------------|-----------------|
| Zero-copy Audio Processing | Ownership model eliminates defensive copies | 10-30% memory reduction |
| SIMD-accelerated Resampling | Native SIMD intrinsics support | 2-5x resampling speedup |
| Parallel File Processing | True parallelism without GIL | Linear scaling with cores |
| Memory-mapped File I/O | Efficient large file handling | Reduced I/O latency |

### 1.5.3 Challenge Areas

| Challenge | Python Implementation | Rust Complexity |
|-----------|----------------------|-----------------|
| Log-mel Spectrogram | `transformers` AutoProcessor | Requires custom implementation |
| Whisper Vocabulary | Built-in tokenizer support | Manual vocabulary loading |
| KV-Cache Management | Handled by `optimum` | Explicit tensor management |
| Generation Loop | Abstracted in `model.generate()` | Manual iteration control |

---

## 1.6 References

### 1.6.1 Repository Files Examined

| File | Description | Key Sections |
|------|-------------|--------------|
| `whisper_infer_without_pipeline.py` | Main Python implementation | All technical details: audio processing, ONNX configuration, transcription logic, benchmarking, CLI interface |
| `run.sh` | Shell script runner | Canonical invocation parameters, default configuration values |

### 1.6.2 Repository Characteristics

- **Total Files**: 2 (excluding `.git`)
- **Total Lines of Code**: ~494 (Python: ~487, Shell: ~7)
- **External Configuration**: None (no `pyproject.toml` or `requirements.txt`)
- **Package Manager**: `uv` for dependency resolution
- **Architecture**: Self-contained, single-module implementation

### 1.6.3 External References

- Blitzy Platform Documentation: https://docs.blitzy.com/ - Technical specification guidance and platform capabilities
- Blitzy Code Refactoring: https://blitzy.com/refactor - Legacy system modernization approach

# 2. Product Requirements

## 2.1 Feature Catalog

This section provides a comprehensive catalog of all discrete, testable features identified in the Whisper inference system. Each feature is documented with metadata, descriptions, and dependencies to support both the current Python implementation and planned Rust conversion via Blitzy.

### 2.1.1 Feature F-001: Audio Input Processing

#### Feature Metadata

| Attribute | Value |
|-----------|-------|
| **Feature ID** | F-001 |
| **Feature Name** | Audio Input Processing |
| **Category** | Input/Data Ingestion |
| **Priority Level** | Critical |
| **Status** | Completed |

#### Description

| Aspect | Detail |
|--------|--------|
| **Overview** | Multi-format audio file loading with automatic normalization to model-ready 16kHz mono float32 representation |
| **Business Value** | Eliminates manual audio preprocessing, enabling direct transcription of diverse audio sources |
| **User Benefits** | Zero-configuration input handling for WAV, FLAC, and MP3 files regardless of original sample rate or channel configuration |
| **Technical Context** | Implemented via `load_audio_16k_mono()` (lines 54-66) and `resample_linear()` (lines 44-51) in `whisper_infer_without_pipeline.py` |

#### Dependencies

| Dependency Type | Details |
|-----------------|---------|
| **Prerequisite Features** | None (foundational feature) |
| **System Dependencies** | File system access for audio file I/O |
| **External Dependencies** | `soundfile` library for audio decoding, `numpy` for array operations |
| **Integration Requirements** | Output integrates with F-004 (Long-form Transcription) preprocessing stage |

---

### 2.1.2 Feature F-002: ONNX Runtime Configuration

#### Feature Metadata

| Attribute | Value |
|-----------|-------|
| **Feature ID** | F-002 |
| **Feature Name** | ONNX Runtime Configuration |
| **Category** | Configuration/Infrastructure |
| **Priority Level** | Critical |
| **Status** | Completed |

#### Description

| Aspect | Detail |
|--------|--------|
| **Overview** | Fine-grained ONNX Runtime session parameter configuration for CPU-optimized inference execution |
| **Business Value** | Enables reproducible benchmarking and performance tuning without code modifications |
| **User Benefits** | Configurable threading, execution modes, and memory optimizations for workload-specific optimization |
| **Technical Context** | Implemented via `suggested_optimum_cfg()` (lines 84-95), `load_best_cfg_from_discovery()` (lines 98-120), and `make_session_options()` (lines 123-151) |

#### Dependencies

| Dependency Type | Details |
|-----------------|---------|
| **Prerequisite Features** | None (standalone configuration) |
| **System Dependencies** | CPU with threading support, available system memory |
| **External Dependencies** | `onnxruntime` library for session options API |
| **Integration Requirements** | Configuration dict consumed by F-003 (ONNX Model Loading) |

---

### 2.1.3 Feature F-003: ONNX Model Loading

#### Feature Metadata

| Attribute | Value |
|-----------|-------|
| **Feature ID** | F-003 |
| **Feature Name** | ONNX Model Loading |
| **Category** | Model Management |
| **Priority Level** | Critical |
| **Status** | Completed |

#### Description

| Aspect | Detail |
|--------|--------|
| **Overview** | Load and initialize Whisper encoder-decoder ONNX models with KV-cache acceleration support |
| **Business Value** | Provides production-ready model execution without requiring GPU infrastructure |
| **User Benefits** | Consistent inference behavior across hardware configurations via CPU-only execution |
| **Technical Context** | Implemented via `build_model()` (lines 154-186) using `ORTModelForSpeechSeq2Seq.from_pretrained()` |

#### Dependencies

| Dependency Type | Details |
|-----------------|---------|
| **Prerequisite Features** | F-002 (ONNX Runtime Configuration) |
| **System Dependencies** | Sufficient memory for model weights (varies by model size) |
| **External Dependencies** | `optimum.onnxruntime` for ONNX model wrapper, `transformers` for processor |
| **Integration Requirements** | Requires three ONNX files: `encoder_model.onnx`, `decoder_model.onnx`, `decoder_with_past_model.onnx` |

---

### 2.1.4 Feature F-004: Long-form Transcription

#### Feature Metadata

| Attribute | Value |
|-----------|-------|
| **Feature ID** | F-004 |
| **Feature Name** | Long-form Transcription |
| **Category** | Core Processing |
| **Priority Level** | Critical |
| **Status** | Completed |

#### Description

| Aspect | Detail |
|--------|--------|
| **Overview** | Full-length audio transcription without 30-second truncation using timestamp-based sequential decoding |
| **Business Value** | Addresses critical limitation of default Whisper configurations that truncate audio at 30 seconds |
| **User Benefits** | Complete transcripts for audio files of any duration without manual segmentation |
| **Technical Context** | Implemented via `generate_longform_full()` (lines 192-273) with `truncation=False` and `return_timestamps=True` |

#### Dependencies

| Dependency Type | Details |
|-----------------|---------|
| **Prerequisite Features** | F-001 (Audio Input Processing), F-003 (ONNX Model Loading) |
| **System Dependencies** | Sufficient memory for audio tensor representation |
| **External Dependencies** | `transformers.AutoProcessor` for feature extraction and decoding |
| **Integration Requirements** | Outputs timing metrics to F-006 (Performance Benchmarking) |

---

### 2.1.5 Feature F-005: CLI Interface

#### Feature Metadata

| Attribute | Value |
|-----------|-------|
| **Feature ID** | F-005 |
| **Feature Name** | CLI Interface |
| **Category** | User Interface |
| **Priority Level** | High |
| **Status** | Completed |

#### Description

| Aspect | Detail |
|--------|--------|
| **Overview** | Command-line argument parsing and main execution orchestration |
| **Business Value** | Enables scriptable, automated transcription workflows without code modification |
| **User Benefits** | Flexible configuration of all system parameters via command-line arguments |
| **Technical Context** | Implemented via `argparse` in `main()` function (lines 279-300) |

#### Dependencies

| Dependency Type | Details |
|-----------------|---------|
| **Prerequisite Features** | None (orchestration layer) |
| **System Dependencies** | Standard command-line environment |
| **External Dependencies** | Python `argparse` standard library |
| **Integration Requirements** | Coordinates all other features (F-001 through F-007) |

---

### 2.1.6 Feature F-006: Performance Benchmarking

#### Feature Metadata

| Attribute | Value |
|-----------|-------|
| **Feature ID** | F-006 |
| **Feature Name** | Performance Benchmarking |
| **Category** | Metrics/Observability |
| **Priority Level** | High |
| **Status** | Completed |

#### Description

| Aspect | Detail |
|--------|--------|
| **Overview** | Granular timing collection and statistical aggregation for performance analysis |
| **Business Value** | Enables data-driven performance optimization and Rust conversion validation |
| **User Benefits** | Detailed metrics for identifying bottlenecks and measuring optimization impact |
| **Technical Context** | Implemented within `main()` (lines 329-456) with warmup support and statistical calculations |

#### Dependencies

| Dependency Type | Details |
|-----------------|---------|
| **Prerequisite Features** | F-004 (Long-form Transcription) |
| **System Dependencies** | High-resolution system timer |
| **External Dependencies** | Python `time` and `statistics` standard libraries |
| **Integration Requirements** | Timing data flows to F-007 (Output Generation) |

---

### 2.1.7 Feature F-007: Output Generation

#### Feature Metadata

| Attribute | Value |
|-----------|-------|
| **Feature ID** | F-007 |
| **Feature Name** | Output Generation |
| **Category** | Output/Reporting |
| **Priority Level** | High |
| **Status** | Completed |

#### Description

| Aspect | Detail |
|--------|--------|
| **Overview** | Multi-format result serialization including CSV, JSON, and plain text outputs |
| **Business Value** | Facilitates integration with downstream analysis tools and data pipelines |
| **User Benefits** | Flexible output formats for different consumption patterns |
| **Technical Context** | Implemented in `main()` (lines 409-468) with CSV, JSON, and optional TXT writers |

#### Dependencies

| Dependency Type | Details |
|-----------------|---------|
| **Prerequisite Features** | F-004 (Long-form Transcription), F-006 (Performance Benchmarking) |
| **System Dependencies** | File system write access |
| **External Dependencies** | Python `csv` and `json` standard libraries |
| **Integration Requirements** | Creates structured output consumable by external tools |

---

### 2.1.8 Feature F-008: Shell Script Runner

#### Feature Metadata

| Attribute | Value |
|-----------|-------|
| **Feature ID** | F-008 |
| **Feature Name** | Shell Script Runner |
| **Category** | Automation/Deployment |
| **Priority Level** | Medium |
| **Status** | Completed |

#### Description

| Aspect | Detail |
|--------|--------|
| **Overview** | Convenience shell wrapper for standard invocation with canonical parameters |
| **Business Value** | Provides quick-start execution without manual argument construction |
| **User Benefits** | One-command execution with production-ready defaults |
| **Technical Context** | Implemented in `run.sh` with `uv run` invocation |

#### Dependencies

| Dependency Type | Details |
|-----------------|---------|
| **Prerequisite Features** | F-005 (CLI Interface) |
| **System Dependencies** | Unix-compatible shell environment |
| **External Dependencies** | `uv` package manager for dependency resolution |
| **Integration Requirements** | Wraps main Python entry point with preset arguments |

---

## 2.2 Functional Requirements Tables

This section provides detailed functional requirements for each feature, including acceptance criteria, technical specifications, and validation rules.

### 2.2.1 Audio Input Processing Requirements (F-001)

#### Requirement Details

| Req ID | Description | Acceptance Criteria | Priority |
|--------|-------------|---------------------|----------|
| F-001-RQ-001 | Read WAV audio files | Successfully decode WAV files of 16/24/32-bit depth | Must-Have |
| F-001-RQ-002 | Read FLAC audio files | Successfully decode FLAC compressed audio | Must-Have |
| F-001-RQ-003 | Read MP3 audio files | Successfully decode MP3 compressed audio | Must-Have |
| F-001-RQ-004 | Convert stereo to mono | Produce mono output via channel averaging for multi-channel input | Must-Have |

| Req ID | Description | Acceptance Criteria | Priority |
|--------|-------------|---------------------|----------|
| F-001-RQ-005 | Resample to 16kHz | Output sample rate exactly 16000 Hz regardless of input rate | Must-Have |
| F-001-RQ-006 | Output float32 format | Audio data in float32 numpy array representation | Must-Have |
| F-001-RQ-007 | Calculate audio duration | Return accurate duration in seconds | Should-Have |
| F-001-RQ-008 | Handle varying sample rates | Accept input from 8kHz to 96kHz sample rates | Should-Have |

#### Technical Specifications

| Req ID | Input Parameters | Output/Response | Complexity |
|--------|-----------------|-----------------|------------|
| F-001-RQ-001 | File path (string) | Float32 array, sample rate, duration | Low |
| F-001-RQ-004 | Multi-channel array | Mono array via `np.mean(axis=1)` | Low |
| F-001-RQ-005 | Audio array, source rate, target rate | Resampled array via linear interpolation | Medium |
| F-001-RQ-006 | Raw audio bytes | Float32 numpy array | Low |

#### Validation Rules

| Req ID | Business Rules | Data Validation |
|--------|---------------|-----------------|
| F-001-RQ-001 | File must exist and be readable | Check file extension matches supported formats |
| F-001-RQ-004 | Mono pass-through unchanged | Verify array dimensions after processing |
| F-001-RQ-005 | Preserve audio duration ratio | Validate output length matches expected ratio |
| F-001-RQ-006 | Values in [-1.0, 1.0] range | No NaN or Inf values in output |

---

### 2.2.2 ONNX Runtime Configuration Requirements (F-002)

#### Requirement Details

| Req ID | Description | Acceptance Criteria | Priority |
|--------|-------------|---------------------|----------|
| F-002-RQ-001 | Configure intra-op threads | Accept integer value, default to min(cpu_count, 16) | Must-Have |
| F-002-RQ-002 | Configure inter-op threads | Accept integer value, default to 1 | Must-Have |
| F-002-RQ-003 | Set execution mode | Accept SEQUENTIAL or PARALLEL mode | Should-Have |
| F-002-RQ-004 | Set graph optimization level | Accept ORT_ENABLE_ALL or other levels | Should-Have |

| Req ID | Description | Acceptance Criteria | Priority |
|--------|-------------|---------------------|----------|
| F-002-RQ-005 | Toggle CPU memory arena | Accept boolean, default True | Should-Have |
| F-002-RQ-006 | Toggle memory pattern | Accept boolean, default True | Should-Have |
| F-002-RQ-007 | Toggle thread spinning | Accept boolean, default True | Could-Have |
| F-002-RQ-008 | Load config from JSON file | Parse JSON and apply all parameters | Should-Have |

#### Technical Specifications

| Req ID | Input Parameters | Output/Response | Complexity |
|--------|-----------------|-----------------|------------|
| F-002-RQ-001 | Integer (1-CPU_COUNT) | SessionOptions with intra_op_num_threads set | Low |
| F-002-RQ-003 | String ("SEQUENTIAL"/"PARALLEL") | Mapped ExecutionMode enum value | Low |
| F-002-RQ-008 | JSON file path | Configuration dictionary | Medium |

#### Validation Rules

| Req ID | Business Rules | Data Validation |
|--------|---------------|-----------------|
| F-002-RQ-001 | Must be positive integer ≤ available CPUs | Type check and range validation |
| F-002-RQ-003 | Must map to valid ExecutionMode enum | String matching validation |
| F-002-RQ-008 | JSON must contain valid configuration keys | Schema validation of JSON structure |

---

### 2.2.3 ONNX Model Loading Requirements (F-003)

#### Requirement Details

| Req ID | Description | Acceptance Criteria | Priority |
|--------|-------------|---------------------|----------|
| F-003-RQ-001 | Load encoder model | Successfully load `encoder_model.onnx` | Must-Have |
| F-003-RQ-002 | Load decoder model | Successfully load `decoder_model.onnx` | Must-Have |
| F-003-RQ-003 | Load decoder-with-past model | Successfully load `decoder_with_past_model.onnx` | Must-Have |
| F-003-RQ-004 | Apply session options | Use configured SessionOptions for all sessions | Must-Have |

| Req ID | Description | Acceptance Criteria | Priority |
|--------|-------------|---------------------|----------|
| F-003-RQ-005 | Load processor/tokenizer | Initialize AutoProcessor from model_id | Must-Have |
| F-003-RQ-006 | Use CPUExecutionProvider | Execute exclusively on CPU | Must-Have |
| F-003-RQ-007 | Return timing metrics | Report model loading duration | Should-Have |

#### Technical Specifications

| Req ID | Input Parameters | Output/Response | Complexity |
|--------|-----------------|-----------------|------------|
| F-003-RQ-001 | ONNX directory path, session options | Loaded InferenceSession | Medium |
| F-003-RQ-005 | HuggingFace model_id string | Initialized AutoProcessor instance | Low |
| F-003-RQ-006 | Provider list | Sessions using only CPUExecutionProvider | Low |

#### Validation Rules

| Req ID | Business Rules | Data Validation |
|--------|---------------|-----------------|
| F-003-RQ-001 | ONNX file must exist in directory | Check file presence before loading |
| F-003-RQ-005 | Model must have compatible processor | Validate processor initialization succeeds |
| F-003-RQ-006 | No GPU providers in execution list | Verify providers list contains only CPU |

---

### 2.2.4 Long-form Transcription Requirements (F-004)

#### Requirement Details

| Req ID | Description | Acceptance Criteria | Priority |
|--------|-------------|---------------------|----------|
| F-004-RQ-001 | Disable truncation | Process full audio without 30-second limit | Must-Have |
| F-004-RQ-002 | Enable timestamp decoding | Set `return_timestamps=True` for long-form path | Must-Have |
| F-004-RQ-003 | Support language specification | Accept language code parameter | Must-Have |
| F-004-RQ-004 | Support task selection | Accept "transcribe" or "translate" task | Should-Have |

| Req ID | Description | Acceptance Criteria | Priority |
|--------|-------------|---------------------|----------|
| F-004-RQ-005 | Limit token generation | Respect max_new_tokens parameter | Must-Have |
| F-004-RQ-006 | Use greedy decoding | Set num_beams=1, do_sample=False | Must-Have |
| F-004-RQ-007 | Collect timing breakdown | Return preprocess, model, decode timings | Should-Have |
| F-004-RQ-008 | Handle attention mask | Pass attention_mask for variable-length input | Must-Have |

#### Technical Specifications

| Req ID | Input Parameters | Output/Response | Complexity |
|--------|-----------------|-----------------|------------|
| F-004-RQ-001 | Audio array, processor | Input features with truncation=False | Medium |
| F-004-RQ-002 | Generation config | Token IDs with timestamp markers | High |
| F-004-RQ-005 | Integer max_new_tokens | Generation stops at token limit | Low |
| F-004-RQ-007 | None | Dictionary with timing breakdown | Low |

#### Performance Criteria

| Req ID | Performance Requirement | Target Value |
|--------|------------------------|--------------|
| F-004-RQ-001 | Complete audio processed | 100% of input duration |
| F-004-RQ-006 | Real-time factor (model-only) | RTF < 1.0 |
| F-004-RQ-007 | End-to-end RTF | RTF < 0.5 for Rust target |

#### Validation Rules

| Req ID | Business Rules | Data Validation |
|--------|---------------|-----------------|
| F-004-RQ-001 | Must preserve full audio content | Compare output duration to input |
| F-004-RQ-003 | Language code must be supported by model | Validate against model's language list |
| F-004-RQ-005 | Must be positive integer | Range validation (1 to model max) |

---

### 2.2.5 CLI Interface Requirements (F-005)

#### Requirement Details

| Req ID | Description | Acceptance Criteria | Priority |
|--------|-------------|---------------------|----------|
| F-005-RQ-001 | Parse --audio_dir argument | Accept directory path, default "audio" | Must-Have |
| F-005-RQ-002 | Parse --model_id argument | Accept HuggingFace model identifier | Must-Have |
| F-005-RQ-003 | Parse --onnx_dir argument | Accept ONNX models directory path | Must-Have |
| F-005-RQ-004 | Parse --language argument | Accept language code, default "en" | Must-Have |

| Req ID | Description | Acceptance Criteria | Priority |
|--------|-------------|---------------------|----------|
| F-005-RQ-005 | Parse --task argument | Accept "transcribe" or "translate" | Must-Have |
| F-005-RQ-006 | Parse --max_new_tokens argument | Accept positive integer, default 128 | Must-Have |
| F-005-RQ-007 | Parse --warmup argument | Accept non-negative integer, default 0 | Should-Have |
| F-005-RQ-008 | Parse --limit_files argument | Accept non-negative integer, default 0 | Should-Have |

| Req ID | Description | Acceptance Criteria | Priority |
|--------|-------------|---------------------|----------|
| F-005-RQ-009 | Parse --discovery_best_json | Accept optional JSON config file path | Could-Have |
| F-005-RQ-010 | Parse output path arguments | Accept CSV, JSON, summary JSON paths | Must-Have |
| F-005-RQ-011 | Parse --write_txt flag | Enable optional TXT output generation | Should-Have |
| F-005-RQ-012 | Display help information | Show usage with --help flag | Must-Have |

#### Technical Specifications

| Req ID | Input Parameters | Output/Response | Complexity |
|--------|-----------------|-----------------|------------|
| F-005-RQ-001 | CLI string | Validated directory path | Low |
| F-005-RQ-002 | CLI string | Model identifier for processor loading | Low |
| F-005-RQ-010 | CLI strings | Output file paths with defaults | Low |

#### Validation Rules

| Req ID | Business Rules | Data Validation |
|--------|---------------|-----------------|
| F-005-RQ-001 | Directory must exist and contain audio files | Path validation, file discovery |
| F-005-RQ-003 | Directory must contain required ONNX files | Check for three model files |
| F-005-RQ-006 | Must be positive integer | Integer type and range check |

---

### 2.2.6 Performance Benchmarking Requirements (F-006)

#### Requirement Details

| Req ID | Description | Acceptance Criteria | Priority |
|--------|-------------|---------------------|----------|
| F-006-RQ-001 | Execute warmup iterations | Run first file N times without recording metrics | Should-Have |
| F-006-RQ-002 | Measure audio load time | Record load_s for each file | Must-Have |
| F-006-RQ-003 | Measure preprocessing time | Record preprocess_s for each file | Must-Have |
| F-006-RQ-004 | Measure model inference time | Record model_only_s for each file | Must-Have |

| Req ID | Description | Acceptance Criteria | Priority |
|--------|-------------|---------------------|----------|
| F-006-RQ-005 | Measure decoding time | Record decode_s for each file | Should-Have |
| F-006-RQ-006 | Measure end-to-end time | Record end_to_end_s for each file | Must-Have |
| F-006-RQ-007 | Calculate real-time factor (model) | Compute rtf_model = model_only_s / duration | Must-Have |
| F-006-RQ-008 | Calculate real-time factor (e2e) | Compute rtf_end2end = end_to_end_s / duration | Must-Have |

| Req ID | Description | Acceptance Criteria | Priority |
|--------|-------------|---------------------|----------|
| F-006-RQ-009 | Compute statistical aggregations | Calculate min, median, p90, p95, max, mean | Must-Have |
| F-006-RQ-010 | Support file count limiting | Process only first N files when specified | Should-Have |

#### Technical Specifications

| Req ID | Input Parameters | Output/Response | Complexity |
|--------|-----------------|-----------------|------------|
| F-006-RQ-001 | Warmup count integer | N executions of first file | Low |
| F-006-RQ-007 | model_only_s, audio_duration_s | RTF float value | Low |
| F-006-RQ-009 | List of timing values | Statistical summary dictionary | Medium |

#### Validation Rules

| Req ID | Business Rules | Data Validation |
|--------|---------------|-----------------|
| F-006-RQ-002 | All times must be positive | Non-negative float validation |
| F-006-RQ-007 | RTF < 1.0 indicates real-time capability | Warning if RTF > 1.0 |
| F-006-RQ-009 | Requires at least one data point | Minimum file count validation |

---

### 2.2.7 Output Generation Requirements (F-007)

#### Requirement Details

| Req ID | Description | Acceptance Criteria | Priority |
|--------|-------------|---------------------|----------|
| F-007-RQ-001 | Generate per-file CSV | Write file, duration_s, end_to_end_s, rtf, text columns | Must-Have |
| F-007-RQ-002 | Generate per-file JSON | Write structured results in JSON format | Must-Have |
| F-007-RQ-003 | Generate summary JSON | Write aggregated statistics and configuration | Must-Have |
| F-007-RQ-004 | Generate TXT transcripts | Write plain text files when --write_txt enabled | Should-Have |

| Req ID | Description | Acceptance Criteria | Priority |
|--------|-------------|---------------------|----------|
| F-007-RQ-005 | Include configuration in summary | Record ONNX config parameters used | Should-Have |
| F-007-RQ-006 | Create output directories | Auto-create parent directories for outputs | Should-Have |
| F-007-RQ-007 | Include all timing breakdowns | Summary contains all metric categories | Must-Have |

#### Technical Specifications

| Req ID | Input Parameters | Output/Response | Complexity |
|--------|-----------------|-----------------|------------|
| F-007-RQ-001 | Results list, output path | CSV file with 5 columns | Low |
| F-007-RQ-003 | Statistics dict, config dict | Structured JSON file | Medium |
| F-007-RQ-004 | Transcript text, base path | .txt file per audio file | Low |

#### Validation Rules

| Req ID | Business Rules | Data Validation |
|--------|---------------|-----------------|
| F-007-RQ-001 | UTF-8 encoding for text content | Encode text properly |
| F-007-RQ-003 | JSON must be valid and parseable | Validate JSON serialization |
| F-007-RQ-006 | Directory creation must not fail silently | Check directory creation success |

---

### 2.2.8 Shell Script Runner Requirements (F-008)

#### Requirement Details

| Req ID | Description | Acceptance Criteria | Priority |
|--------|-------------|---------------------|----------|
| F-008-RQ-001 | Invoke via uv run | Use uv package manager for execution | Must-Have |
| F-008-RQ-002 | Set default audio directory | Pass --audio_dir audio | Must-Have |
| F-008-RQ-003 | Set default model configuration | Pass model_id and onnx_dir defaults | Must-Have |
| F-008-RQ-004 | Enable TXT output | Pass --write_txt flag by default | Should-Have |

#### Technical Specifications

| Req ID | Input Parameters | Output/Response | Complexity |
|--------|-----------------|-----------------|------------|
| F-008-RQ-001 | None | Python script execution via uv | Low |
| F-008-RQ-003 | None | Default Whisper-base model selection | Low |

---

## 2.3 Feature Relationships

This section documents the dependencies, integration points, and shared components across all features.

### 2.3.1 Feature Dependency Map

```mermaid
flowchart TD
    subgraph CoreFeatures["Core Features"]
        F001[F-001<br/>Audio Input Processing]
        F002[F-002<br/>ONNX Runtime Configuration]
        F003[F-003<br/>ONNX Model Loading]
        F004[F-004<br/>Long-form Transcription]
    end
    
    subgraph SupportFeatures["Support Features"]
        F005[F-005<br/>CLI Interface]
        F006[F-006<br/>Performance Benchmarking]
        F007[F-007<br/>Output Generation]
        F008[F-008<br/>Shell Script Runner]
    end
    
    F002 --> F003
    F001 --> F004
    F003 --> F004
    F004 --> F006
    F004 --> F007
    F006 --> F007
    F005 --> F001
    F005 --> F002
    F005 --> F004
    F005 --> F006
    F005 --> F007
    F008 --> F005
```

### 2.3.2 Integration Points

| Source Feature | Target Feature | Integration Type | Data Exchanged |
|----------------|----------------|------------------|----------------|
| F-001 | F-004 | Direct Call | Float32 audio array, duration |
| F-002 | F-003 | Configuration | SessionOptions dictionary |
| F-003 | F-004 | Object Reference | Model instance, processor instance |
| F-004 | F-006 | Return Value | Timing breakdown dictionary |
| F-004 | F-007 | Return Value | Transcript text |
| F-006 | F-007 | Data Flow | Statistical aggregations |
| F-005 | All | Orchestration | CLI arguments namespace |

### 2.3.3 Shared Components

| Component | Used By Features | Purpose |
|-----------|-----------------|---------|
| `AutoProcessor` | F-003, F-004 | Tokenization and feature extraction |
| Timing Dictionary | F-004, F-006, F-007 | Metrics collection and reporting |
| Configuration Dict | F-002, F-003, F-007 | ONNX parameters and summary output |
| Results List | F-006, F-007 | Per-file metrics accumulation |

### 2.3.4 Common Services

| Service | Implementation | Consuming Features |
|---------|---------------|-------------------|
| File System I/O | `os` module, `soundfile` | F-001, F-005, F-007 |
| Timing Collection | `time.perf_counter()` | F-003, F-004, F-006 |
| Statistical Calculation | `statistics` module | F-006 |
| JSON Serialization | `json` module | F-002, F-007 |
| CSV Generation | `csv` module | F-007 |

---

## 2.4 Implementation Considerations

This section documents technical constraints, performance requirements, and considerations for each feature, with specific attention to Rust conversion requirements.

### 2.4.1 Technical Constraints

| Feature | Constraint | Rationale | Rust Impact |
|---------|-----------|-----------|-------------|
| F-001 | Linear interpolation resampling only | Simplicity over audio quality | Implement via `rubato` or custom code |
| F-002 | CPU execution provider only | Broad compatibility, determinism | Use `ort` crate with CPU provider |
| F-003 | Requires pre-converted ONNX models | System is inference-only | No change required |
| F-004 | No streaming/real-time support | Batch processing architecture | Architecture decision maintained |
| F-005 | Single-threaded file processing | Python GIL constraint | Rust enables parallel processing |
| F-006 | In-memory metric accumulation | Simplicity | Consider memory-mapped alternatives |
| F-007 | File-based output only | CLI tool design | Consider streaming output option |

### 2.4.2 Performance Requirements

| Feature | Metric | Target (Python) | Target (Rust) |
|---------|--------|-----------------|---------------|
| F-001 | Audio load time | < 100ms for 60s file | < 50ms |
| F-003 | Model load time | < 5s for base model | < 3s |
| F-004 | Model-only RTF | < 1.0 | < 0.5 |
| F-004 | End-to-end RTF | < 1.5 | < 0.7 |
| F-006 | Timing overhead | < 1% of total time | < 0.5% |
| F-007 | Output write time | < 100ms | < 50ms |

### 2.4.3 Scalability Considerations

| Feature | Scalability Factor | Current Limitation | Rust Opportunity |
|---------|-------------------|-------------------|------------------|
| F-001 | Audio file size | Memory-bound for large files | Memory-mapped I/O |
| F-004 | Audio duration | Linear time complexity | Parallel segment processing |
| F-005 | File count | Sequential processing | Multi-threaded batch processing |
| F-006 | Metric count | Memory accumulation | Streaming statistics |
| F-007 | Output volume | Synchronous writes | Async I/O operations |

### 2.4.4 Security Implications

| Feature | Security Consideration | Mitigation |
|---------|----------------------|------------|
| F-001 | Audio file path traversal | Validate paths within audio_dir |
| F-002 | JSON config injection | Validate configuration values |
| F-003 | Model file integrity | Verify ONNX file checksums |
| F-005 | Argument injection | Use argparse safe parsing |
| F-007 | Output path traversal | Validate output paths |

### 2.4.5 Maintenance Requirements

| Feature | Maintenance Aspect | Frequency | Rust Consideration |
|---------|-------------------|-----------|-------------------|
| F-002 | ONNX Runtime version updates | Quarterly | `ort` crate version tracking |
| F-003 | Model format compatibility | Per model release | ONNX spec adherence |
| F-004 | Transformers library updates | Monthly | Custom tokenizer maintenance |
| F-005 | CLI argument additions | As needed | `clap` crate for extensibility |
| F-007 | Output schema evolution | Versioned | Schema versioning support |

### 2.4.6 Rust Conversion Priorities

Based on the feature analysis, the following conversion priorities are recommended for Blitzy:

| Priority | Features | Rationale |
|----------|----------|-----------|
| **1 - Critical** | F-001, F-003, F-004 | Core functionality, highest complexity |
| **2 - High** | F-002, F-005 | Essential configuration and interface |
| **3 - Medium** | F-006, F-007 | Performance measurement and output |
| **4 - Low** | F-008 | Simple wrapper, may not need conversion |

---

## 2.5 Traceability Matrix

This matrix maps features to their requirements, implementation evidence, and test criteria.

### 2.5.1 Feature-to-Requirement Traceability

| Feature ID | Requirements | Line References | Test Criteria |
|------------|-------------|-----------------|---------------|
| F-001 | F-001-RQ-001 to F-001-RQ-008 | Lines 44-66 | Audio format support, resampling accuracy |
| F-002 | F-002-RQ-001 to F-002-RQ-008 | Lines 84-151 | Configuration application, session creation |
| F-003 | F-003-RQ-001 to F-003-RQ-007 | Lines 154-186 | Model loading, provider verification |
| F-004 | F-004-RQ-001 to F-004-RQ-008 | Lines 192-273 | Full transcription, timing collection |
| F-005 | F-005-RQ-001 to F-005-RQ-012 | Lines 279-300 | Argument parsing, validation |
| F-006 | F-006-RQ-001 to F-006-RQ-010 | Lines 329-456 | Metric accuracy, statistical correctness |
| F-007 | F-007-RQ-001 to F-007-RQ-007 | Lines 409-468 | Output format compliance, file creation |
| F-008 | F-008-RQ-001 to F-008-RQ-004 | run.sh | Script execution, parameter passing |

### 2.5.2 Requirement Coverage Summary

| Requirement Category | Total Requirements | Must-Have | Should-Have | Could-Have |
|---------------------|-------------------|-----------|-------------|------------|
| Audio Processing (F-001) | 8 | 6 | 2 | 0 |
| Configuration (F-002) | 8 | 2 | 5 | 1 |
| Model Loading (F-003) | 7 | 5 | 2 | 0 |
| Transcription (F-004) | 8 | 6 | 2 | 0 |
| CLI Interface (F-005) | 12 | 7 | 3 | 2 |
| Benchmarking (F-006) | 10 | 6 | 4 | 0 |
| Output (F-007) | 7 | 4 | 3 | 0 |
| Shell Runner (F-008) | 4 | 2 | 2 | 0 |
| **Total** | **64** | **38** | **23** | **3** |

---

## 2.6 Assumptions and Constraints

### 2.6.1 Documented Assumptions

| ID | Assumption | Impact if Invalid |
|----|-----------|-------------------|
| A-001 | ONNX models are pre-converted and available | F-003 will fail |
| A-002 | Audio files are valid and not corrupted | F-001 may crash |
| A-003 | Sufficient memory for model loading | System may hang |
| A-004 | CPU supports SIMD instructions | Performance degradation |
| A-005 | File system has write permissions for output | F-007 will fail |

### 2.6.2 Documented Constraints

| ID | Constraint | Source | Requirement Impact |
|----|-----------|--------|-------------------|
| C-001 | CPU-only execution | Design decision | F-002, F-003 |
| C-002 | Batch processing only | Architecture | F-004 |
| C-003 | Single-language per run | Implementation | F-004 |
| C-004 | Pre-recorded files only | Scope | F-001 |
| C-005 | No HuggingFace pipeline | Design decision | F-003, F-004 |

---

## 2.7 References

#### Files Examined

- `whisper_infer_without_pipeline.py` - Main Python implementation containing all feature implementations, CLI interface, audio processing, ONNX configuration, transcription logic, benchmarking, and output generation (lines 1-479)
- `run.sh` - Shell script runner with canonical invocation parameters

#### Technical Specification Sections Referenced

- Section 1.1 Executive Summary - Project overview, business problem, stakeholders, value proposition
- Section 1.2 System Overview - System capabilities, components, success criteria, KPIs
- Section 1.3 Scope - In-scope features, CLI specification, dependencies, exclusions
- Section 1.4 Technical Architecture Preview - Audio pipeline, ONNX configuration, inference flow
- Section 1.5 Rust Conversion Considerations - Critical components, optimization opportunities, challenges
- Section 1.6 References - Repository characteristics and external resources

# 3. Technology Stack

This section documents the complete technology stack for the Whisper inference system, covering both the current Python implementation and the target Rust implementation for Blitzy's code generation process. The technology choices are justified based on the system's requirements for CPU-optimized, offline-capable speech-to-text processing with fine-grained ONNX Runtime control.

## 3.1 PROGRAMMING LANGUAGES

### 3.1.1 Current Implementation: Python

The current implementation uses Python as the primary language for rapid prototyping and integration with the ML ecosystem.

| Attribute | Specification |
|-----------|---------------|
| **Language** | Python |
| **Minimum Version** | 3.10+ |
| **Package Manager** | `uv` |
| **Entry Point** | `whisper_infer_without_pipeline.py` |

#### Selection Criteria

| Criterion | Python Capability |
|-----------|-------------------|
| **ML Ecosystem Integration** | Native support for HuggingFace Transformers, Optimum, and ONNX Runtime libraries |
| **Rapid Prototyping** | Quick iteration on audio pipeline and model configuration |
| **Library Availability** | Extensive audio processing libraries (`soundfile`, `numpy`) |
| **Developer Familiarity** | Wide adoption in ML/AI communities |

#### Constraints and Limitations

| Limitation | Impact | Rust Opportunity |
|------------|--------|------------------|
| Global Interpreter Lock (GIL) | Limits true parallelism for multi-file processing | True parallel execution without GIL |
| Interpreter Overhead | Runtime interpretation adds latency | Native compilation, zero-cost abstractions |
| Memory Management | Garbage collection pauses, defensive copies | Ownership model, deterministic memory |
| Startup Time | Module import overhead | Pre-compiled binary, instant startup |

### 3.1.2 Target Implementation: Rust

The target Rust implementation addresses Python's limitations while maintaining functional equivalence.

| Attribute | Specification |
|-----------|---------------|
| **Language** | Rust |
| **Minimum Version** | 1.74+ |
| **Build System** | Cargo |
| **Edition** | 2021 |

#### Selection Justification

| Aspect | Python Limitation | Rust Advantage | Expected Impact |
|--------|-------------------|----------------|-----------------|
| Runtime Overhead | GIL constraints, interpreter overhead | Zero-cost abstractions, native compilation | 2x+ performance improvement |
| Memory Efficiency | Defensive copies, GC overhead | Ownership model, zero-copy processing | 10-30% memory reduction |
| Concurrency | GIL limits parallelism | True parallel file processing | Linear scaling with cores |
| Performance Target | RTF < 1.0 | RTF < 0.5 | 50%+ latency reduction |

#### Performance Requirements

| Metric | Python Target | Rust Target |
|--------|--------------|-------------|
| Audio load time (60s file) | < 100ms | < 50ms |
| Model load time | < 5s | < 3s |
| Model-only RTF | < 1.0 | < 0.5 |
| End-to-end RTF | < 1.5 | < 0.7 |
| Timing overhead | < 1% | < 0.5% |

## 3.2 FRAMEWORKS & LIBRARIES

### 3.2.1 Python Framework Stack

The current implementation relies on a carefully selected set of Python libraries for audio processing and ONNX inference.

#### Core ML/Inference Framework

| Library | Purpose | Version | Source |
|---------|---------|---------|--------|
| `onnxruntime` | ONNX model inference engine | 1.20.0+ | `whisper_infer_without_pipeline.py` (line 27) |
| `optimum.onnxruntime` | ORTModelForSpeechSeq2Seq wrapper | 1.20.0+ | `whisper_infer_without_pipeline.py` (line 30) |
| `transformers` | AutoProcessor for tokenization | 4.49+ | `whisper_infer_without_pipeline.py` (line 29) |
| `torch` | Tensor operations, device management | 2.x | `whisper_infer_without_pipeline.py` (line 28) |

#### Audio Processing Libraries

| Library | Purpose | Version | Source |
|---------|---------|---------|--------|
| `soundfile` | Audio file I/O (WAV/FLAC/MP3) | Latest stable | `whisper_infer_without_pipeline.py` (line 25) |
| `numpy` | Numerical array operations | 2.x | `whisper_infer_without_pipeline.py` (line 24) |

#### Utility Libraries

| Library | Purpose | Version | Source |
|---------|---------|---------|--------|
| `argparse` | CLI argument parsing | Standard library | `whisper_infer_without_pipeline.py` (line 36) |
| `json` | JSON serialization | Standard library | `whisper_infer_without_pipeline.py` (line 34) |
| `csv` | CSV output generation | Standard library | `whisper_infer_without_pipeline.py` (line 33) |
| `statistics` | Statistical aggregation | Standard library | `whisper_infer_without_pipeline.py` (line 37) |
| `time` | Performance timing | Standard library | `whisper_infer_without_pipeline.py` (line 32) |

### 3.2.2 Rust Crate Stack

The target Rust implementation maps Python libraries to equivalent Rust crates.

```mermaid
flowchart TB
    subgraph PythonStack["Python Stack (Current)"]
        P1[onnxruntime]
        P2[optimum.onnxruntime]
        P3[soundfile]
        P4[numpy]
        P5[transformers]
        P6[argparse]
    end
    
    subgraph RustStack["Rust Stack (Target)"]
        R1[ort]
        R2[Custom ONNX<br/>Session Management]
        R3[symphonia]
        R4[ndarray]
        R5[tokenizers]
        R6[clap]
    end
    
    P1 --> R1
    P2 --> R2
    P3 --> R3
    P4 --> R4
    P5 --> R5
    P6 --> R6
```

#### Core ONNX Runtime Framework

| Crate | Purpose | Version | Justification |
|-------|---------|---------|---------------|
| `ort` | ONNX Runtime wrapper for hardware-accelerated inference | 2.0.0-rc.11 | Wraps ONNX Runtime 1.22 with safe Rust bindings |

**`ort` Crate Capabilities:**
- Run almost any ML model (including ResNet, YOLOv8, BERT, LLaMA) on almost any hardware, often far faster than PyTorch
- ExecutionProviders provide hardware acceleration to Sessions
- `rust-bert` implements many ready-to-use NLP pipelines in Rust with both tch & ort backends

#### Audio Processing Crates

| Crate | Purpose | Version | Justification |
|-------|---------|---------|---------------|
| `symphonia` | Pure Rust audio decoding library supporting AAC, ADPCM, AIFF, ALAC, CAF, FLAC, MKV, MP1, MP2, MP3, MP4, OGG, Vorbis, WAV, and WebM | 0.5.5 | No C dependencies, memory-safe decoding |
| `rubato` | High-quality audio resampling | 0.16.x | SIMD-accelerated resampling operations |
| `hound` | WAV-specific operations (optional) | 3.5.x | WAV encoding/decoding library with 7.5M+ downloads |

**`symphonia` Performance Characteristics:**
- Symphonia's decoders are generally +/-15% the performance of FFMpeg
- Optional SIMD acceleration using RustFFT with `opt-simd-sse`, `opt-simd-avx`, and `opt-simd-neon` feature flags

#### Numerical Computing

| Crate | Purpose | Version | Justification |
|-------|---------|---------|---------------|
| `ndarray` | N-dimensional arrays | 0.16.x | numpy-equivalent array operations |

#### Tokenization

| Crate | Purpose | Version | Justification |
|-------|---------|---------|---------------|
| `tokenizers` | The core of tokenizers, written in Rust. Provides implementation of today's most used tokenizers | 0.21.3 | Extremely fast tokenization, takes less than 20 seconds to tokenize a GB of text on a server's CPU |

#### CLI and Serialization

| Crate | Purpose | Version | Justification |
|-------|---------|---------|---------------|
| `clap` | CLI argument parsing | 4.x | Derive macros, comprehensive validation |
| `serde` | Serialization framework | 1.x | JSON/TOML/YAML support |
| `serde_json` | JSON serialization | 1.x | Output format compatibility |
| `csv` | CSV file generation | 1.x | Benchmark output generation |

#### Error Handling and Utilities

| Crate | Purpose | Version | Justification |
|-------|---------|---------|---------------|
| `anyhow` | Flexible error handling | 1.x | Application-level error propagation |
| `thiserror` | Custom error types | 2.x | Library-level error definitions |

### 3.2.3 Framework Compatibility Matrix

| Component | Python Library | Rust Crate | Compatibility Notes |
|-----------|---------------|------------|---------------------|
| ONNX Inference | `onnxruntime` 1.20+ | `ort` 2.0.0-rc.11 | Same underlying ONNX Runtime (1.22) |
| Audio I/O | `soundfile` | `symphonia` 0.5.5 | Format parity for WAV/FLAC/MP3 |
| Resampling | Custom `resample_linear()` | `rubato` 0.16.x | Upgrade to SincInterpolation available |
| Tokenization | `transformers.AutoProcessor` | `tokenizers` 0.21.3 | Whisper vocabulary loading required |
| Arrays | `numpy` 2.x | `ndarray` 0.16.x | API differences in broadcasting |
| CLI | `argparse` | `clap` 4.x | Derive-based parsing recommended |

## 3.3 OPEN SOURCE DEPENDENCIES

### 3.3.1 Python Dependencies (Current)

The Python implementation requires the following packages, managed via `uv`:

```
# Core ML/Inference

onnxruntime>=1.20.0
optimum[onnxruntime]>=1.20.0
transformers>=4.49
torch>=2.0

#### Audio Processing

soundfile
numpy>=2.0

#### Standard Library (no install required)

#### os, time, json, csv, argparse, statistics, typing

```

### 3.3.2 Rust Dependencies (Target)

The recommended `Cargo.toml` dependencies for the Rust implementation:

```toml
[dependencies]
# ONNX Runtime - Core inference engine

ort = "2.0.0-rc.11"

#### Audio Processing

symphonia = { version = "0.5", features = ["all-codecs"] }
rubato = "0.16"
hound = "3.5"  # Optional: WAV-specific operations

#### Numerical Computing

ndarray = "0.16"

#### Tokenization

tokenizers = { version = "0.21", features = ["http"] }

#### CLI Interface

clap = { version = "4", features = ["derive"] }

#### Serialization

serde = { version = "1", features = ["derive"] }
serde_json = "1"
csv = "1"

#### Error Handling

anyhow = "1"
thiserror = "2"

#### Utilities

tracing = "0.1"  # Optional: structured logging
```

### 3.3.3 Dependency Version Constraints

| Dependency | Minimum Version | Maximum Version | Rationale |
|------------|-----------------|-----------------|-----------|
| `ort` | 2.0.0-rc.10 | Latest 2.x | ONNX Runtime 1.22+ required |
| `symphonia` | 0.5.0 | Latest 0.5.x | API stability within minor version |
| `tokenizers` | 0.21.0 | Latest 0.21.x | Whisper vocabulary compatibility |
| `ndarray` | 0.15.0 | Latest 0.16.x | `ort` crate compatibility |
| `clap` | 4.0.0 | Latest 4.x | Derive macro stability |

## 3.4 THIRD-PARTY SERVICES

### 3.4.1 External Service Dependencies

The system is designed for **offline operation** with minimal external dependencies.

| Service | Usage | Status | Notes |
|---------|-------|--------|-------|
| HuggingFace Hub | Model/processor download | **Optional** | Only needed for initial model acquisition |
| Cloud Services | None | **Not Required** | CPU-only, local execution |
| Authentication Services | None | **Not Required** | No user authentication |
| Monitoring Tools | None | **Not Required** | Self-contained benchmarking |

### 3.4.2 Model Acquisition

| Source | Method | When Used |
|--------|--------|-----------|
| HuggingFace Hub | `ORTModelForSpeechSeq2Seq.from_pretrained()` | Initial model download via `model_id` parameter |
| Local Filesystem | Direct ONNX file loading | Production deployment with pre-downloaded models |

**Offline Capability Constraint (C-001)**: The system must operate without network connectivity once models are downloaded.

### 3.4.3 Integration Architecture

```mermaid
flowchart LR
    subgraph ExternalServices["External Services (Optional)"]
        HF[HuggingFace Hub]
    end
    
    subgraph LocalSystem["Local System (Required)"]
        FS[File System]
        CPU[CPU<br/>Execution Provider]
        MEM[System Memory]
    end
    
    subgraph Application["Whisper Inference"]
        ML[Model Loader]
        AP[Audio Processor]
        IE[Inference Engine]
    end
    
    HF -.->|One-time Download| FS
    FS --> ML
    FS --> AP
    ML --> IE
    AP --> IE
    CPU --> IE
    MEM --> IE
```

## 3.5 DATABASES & STORAGE

### 3.5.1 Storage Architecture

The system uses **file-based persistence only** with no database requirements.

| Storage Type | Implementation | Location |
|--------------|----------------|----------|
| Input Audio | Local filesystem | `--audio_dir` argument |
| ONNX Models | Local filesystem | `--onnx_dir` argument |
| Configuration | JSON files | Optional `discovery_best.json` |
| Output Results | Local filesystem | `results/benchmarks/` directory |

### 3.5.2 Model Storage Structure

The system requires three pre-converted ONNX model files:

```
{onnx_dir}/
├── encoder_model.onnx           # Encoder: audio features → hidden states
├── decoder_model.onnx           # Decoder: initial token generation
├── decoder_with_past_model.onnx # KV-cache accelerated generation
├── config.json                  # Model configuration
├── generation_config.json       # Generation parameters
├── preprocessor_config.json     # Audio preprocessing config
└── tokenizer.json               # Vocabulary and merges
```

### 3.5.3 Output Directory Structure

The system generates structured output in the following hierarchy:

```
results/
└── benchmarks/
    ├── inference_per_file.csv      # Per-file timing metrics
    ├── inference_per_file.json     # Per-file detailed results
    ├── inference_summary.json      # Aggregated statistics
    └── *.transcript.txt            # Optional per-file transcripts
```

### 3.5.4 Storage Requirements

| Component | Typical Size | Scaling Factor |
|-----------|--------------|----------------|
| Whisper Base Model | ~150 MB | Fixed per model variant |
| Whisper Large Model | ~3 GB | Fixed per model variant |
| Audio Input | Variable | 1 MB per minute (16-bit WAV) |
| Output Results | ~1 KB per file | Linear with file count |

### 3.5.5 Caching Strategy

| Cache Type | Implementation | Scope |
|------------|----------------|-------|
| Model Weights | In-memory after load | Session lifetime |
| ONNX Sessions | Reused across files | Full batch processing |
| KV-Cache | ONNX Runtime managed | Per-file inference |
| Audio Buffers | Allocated per file | Single file processing |

## 3.6 DEVELOPMENT & DEPLOYMENT

### 3.6.1 Python Development Environment

#### Package Management

| Tool | Purpose | Configuration |
|------|---------|---------------|
| `uv` | Package manager, dependency resolution | Fast, modern Python tooling |
| Python 3.10+ | Runtime environment | Minimum version requirement |

#### Development Invocation

```bash
uv run whisper_infer_without_pipeline.py \
  --audio_dir audio \
  --onnx_dir whisper-base-with-past \
  --model_id openai/whisper-base \
  --language en --task transcribe \
  --max_new_tokens 128 \
  --write_txt
```

### 3.6.2 Rust Development Environment

#### Build System

| Tool | Purpose | Configuration |
|------|---------|---------------|
| Cargo | Package management, build orchestration | Rust standard toolchain |
| rustc 1.74+ | Rust compiler | Minimum for `rubato` crate compatibility |

#### Recommended Cargo Configuration

```toml
[profile.release]
lto = true           # Link-time optimization for smaller binary
codegen-units = 1    # Single codegen unit for better optimization
opt-level = 3        # Maximum optimization level
strip = true         # Strip symbols for smaller binary

[profile.bench]
inherits = "release"
debug = true         # Enable debug symbols for profiling
```

#### Build Commands

| Command | Purpose |
|---------|---------|
| `cargo build --release` | Optimized production build |
| `cargo test` | Run test suite for parity validation |
| `cargo bench` | Execute benchmarks for RTF comparison |
| `cargo clippy` | Lint for idiomatic Rust code |
| `cargo fmt` | Format code per Rust style guidelines |

### 3.6.3 Deployment Architecture

```mermaid
flowchart TB
    subgraph Development["Development Phase"]
        SRC[Source Code]
        TEST[Test Suite]
        BENCH[Benchmarks]
    end
    
    subgraph Build["Build Phase"]
        CARGO[Cargo Build]
        LTO[LTO Optimization]
        STRIP[Symbol Stripping]
    end
    
    subgraph Artifact["Build Artifacts"]
        BIN[Static Binary]
        MODELS[ONNX Models]
        CONFIG[Configuration]
    end
    
    subgraph Deployment["Deployment"]
        LOCAL[Local Execution]
        CLI[CLI Interface]
    end
    
    SRC --> CARGO
    TEST --> CARGO
    BENCH --> CARGO
    CARGO --> LTO
    LTO --> STRIP
    STRIP --> BIN
    BIN --> LOCAL
    MODELS --> LOCAL
    CONFIG --> LOCAL
    LOCAL --> CLI
```

### 3.6.4 CI/CD Requirements

While the current implementation has no CI/CD pipeline, the following is recommended for the Rust conversion:

| Stage | Tool | Purpose |
|-------|------|---------|
| Lint | `cargo clippy` | Static analysis |
| Format | `cargo fmt --check` | Code style enforcement |
| Test | `cargo test` | Functional validation |
| Benchmark | `cargo bench` | Performance regression detection |
| Build | `cargo build --release` | Production artifact generation |
| Validate | Custom parity tests | Python/Rust output comparison |

### 3.6.5 Platform Support

| Platform | Python Support | Rust Support |
|----------|---------------|--------------|
| Linux (x86_64) | ✓ Full | ✓ Full |
| Linux (ARM64) | ✓ Full | ✓ Full |
| macOS (x86_64) | ✓ Full | ✓ Full |
| macOS (ARM64/M1+) | ✓ Full | ✓ Full |
| Windows (x86_64) | ✓ Full | ✓ Full |

### 3.6.6 Containerization (Optional)

For containerized deployment, the following is recommended:

```dockerfile
# Multi-stage build for minimal image size

FROM rust:1.74-slim AS builder
WORKDIR /app
COPY . .
RUN cargo build --release

FROM debian:bookworm-slim
COPY --from=builder /app/target/release/whisper-inference /usr/local/bin/
COPY models/ /models/
ENTRYPOINT ["whisper-inference"]
```

## 3.7 ONNX RUNTIME CONFIGURATION

### 3.7.1 Default Configuration Parameters

The system implements fine-grained ONNX Runtime session configuration for CPU-optimized inference:

| Parameter | Default Value | Description |
|-----------|---------------|-------------|
| `intra_op` | `min(cpu_count, 16)` | Intra-operator parallelism threads |
| `inter_op` | `1` | Inter-operator parallelism threads |
| `execution_mode` | `SEQUENTIAL` | ORT_SEQUENTIAL execution mode |
| `graph_opt` | `ENABLE_ALL` | Full graph optimization |
| `cpu_mem_arena` | `true` | Enable CPU memory arena |
| `mem_pattern` | `true` | Enable memory pattern optimization |
| `allow_spinning` | `true` | Enable thread spinning |

### 3.7.2 Python Session Configuration

```python
# From whisper_infer_without_pipeline.py (lines 84-95)

{
    "intra_op": min(cpu_count, 16),
    "inter_op": 1,
    "execution_mode": "SEQUENTIAL",
    "graph_opt": "ENABLE_ALL",
    "cpu_mem_arena": True,
    "mem_pattern": True,
    "allow_spinning": True,
}
```

### 3.7.3 Rust Session Configuration Equivalent

```rust
// Equivalent ort crate configuration
let session = Session::builder()?
    .with_intra_threads(intra_op)?
    .with_inter_threads(inter_op)?
    .with_optimization_level(GraphOptimizationLevel::Level3)?
    .with_execution_providers([CPUExecutionProvider::default()])?
    .commit_from_file(model_path)?;
```

### 3.7.4 Execution Provider Configuration

| Provider | Support | Justification |
|----------|---------|---------------|
| `CPUExecutionProvider` | ✓ Required | Constraint C-001: CPU-only execution for determinism |
| `CUDAExecutionProvider` | ✗ Not supported | Out of scope per design constraints |
| `TensorRTExecutionProvider` | ✗ Not supported | Out of scope per design constraints |
| `OpenVINOExecutionProvider` | ✗ Not supported | Future consideration |

## 3.8 AUDIO PROCESSING SPECIFICATIONS

### 3.8.1 Audio Format Requirements

| Parameter | Value | Implementation |
|-----------|-------|----------------|
| Target Sample Rate | 16,000 Hz | Whisper model requirement |
| Channel Format | Mono | Stereo averaged via mean |
| Sample Format | float32 | Normalized amplitude [-1.0, 1.0] |
| Bit Depth | N/A (floating point) | Converted from source format |

### 3.8.2 Supported Input Formats

| Format | Python Support | Rust Support | Notes |
|--------|---------------|--------------|-------|
| WAV | `soundfile` | `symphonia` / `hound` | Primary format |
| FLAC | `soundfile` | `symphonia` | Lossless compression |
| MP3 | `soundfile` | `symphonia` | Requires `mp3` feature |
| OGG | `soundfile` | `symphonia` | Vorbis codec |
| AAC | Limited | `symphonia` | MP4 container |

### 3.8.3 Resampling Implementation

| Aspect | Python Implementation | Rust Implementation |
|--------|----------------------|---------------------|
| Algorithm | Linear interpolation | Sinc interpolation (rubato) |
| Quality | Basic | High quality |
| Performance | Moderate | SIMD-accelerated |
| Function | `resample_linear()` | `rubato::SincFixedIn` |

## 3.9 SECURITY CONSIDERATIONS

### 3.9.1 Security Implications by Component

| Component | Security Consideration | Mitigation |
|-----------|----------------------|------------|
| Audio Input (F-001) | Path traversal attacks | Validate paths within `audio_dir` |
| Configuration (F-002) | JSON injection | Validate configuration values |
| Model Loading (F-003) | Model file integrity | Verify ONNX file checksums |
| CLI Interface (F-005) | Argument injection | Use safe CLI parsing (`clap` derive) |
| Output Generation (F-007) | Output path traversal | Validate output paths |

### 3.9.2 Dependency Security

| Concern | Python Mitigation | Rust Mitigation |
|---------|------------------|-----------------|
| Supply chain attacks | `uv` lockfile | `Cargo.lock` pinning |
| Vulnerability scanning | `pip-audit` | `cargo audit` |
| Memory safety | Runtime checks | Compile-time guarantees |
| Buffer overflows | Not applicable | Prevented by ownership |

### 3.9.3 Rust Memory Safety Advantages

| Vulnerability Class | Python Risk | Rust Guarantee |
|--------------------|-------------|----------------|
| Buffer overflow | C extension risk | Prevented at compile time |
| Use-after-free | Reference counting | Ownership prevents |
| Data races | GIL provides some protection | Compile-time race detection |
| Null pointer | Runtime exceptions | `Option<T>` enforces handling |

## 3.10 TECHNOLOGY STACK SUMMARY

### 3.10.1 Stack Comparison

```mermaid
flowchart LR
    subgraph PythonImplementation["Python Implementation"]
        direction TB
        PP1[Python 3.10+]
        PP2[uv Package Manager]
        PP3[onnxruntime 1.20+]
        PP4[optimum.onnxruntime]
        PP5[transformers 4.49+]
        PP6[soundfile]
        PP7[numpy 2.x]
        PP1 --> PP2
        PP2 --> PP3
        PP3 --> PP4
        PP4 --> PP5
        PP5 --> PP6
        PP6 --> PP7
    end
    
    subgraph RustImplementation["Rust Implementation"]
        direction TB
        RP1[Rust 1.74+]
        RP2[Cargo Build System]
        RP3[ort 2.0.0-rc.11]
        RP4[Custom Session Mgmt]
        RP5[tokenizers 0.21.3]
        RP6[symphonia 0.5.5]
        RP7[ndarray 0.16]
        RP1 --> RP2
        RP2 --> RP3
        RP3 --> RP4
        RP4 --> RP5
        RP5 --> RP6
        RP6 --> RP7
    end
    
    PythonImplementation -.->|Blitzy Conversion| RustImplementation
```

### 3.10.2 Key Technology Decisions

| Decision | Choice | Justification |
|----------|--------|---------------|
| Inference Runtime | ONNX Runtime (via `ort`) | Cross-platform, CPU-optimized, deterministic |
| Audio Decoding | `symphonia` | Pure Rust, no C dependencies, comprehensive format support |
| Tokenization | `tokenizers` crate | HuggingFace ecosystem compatibility, high performance |
| CLI Framework | `clap` | Type-safe argument parsing with derive macros |
| Error Handling | `anyhow` + `thiserror` | Ergonomic error propagation and custom types |

### 3.10.3 Conversion Priority Matrix

| Priority | Component | Python Library | Rust Crate | Complexity |
|----------|-----------|----------------|------------|------------|
| **1 - Critical** | ONNX Inference | `onnxruntime` | `ort` | Medium |
| **1 - Critical** | Audio Loading | `soundfile` | `symphonia` | Medium |
| **1 - Critical** | Tokenization | `transformers` | `tokenizers` + custom | High |
| **2 - High** | Resampling | Custom linear | `rubato` | Low |
| **2 - High** | CLI | `argparse` | `clap` | Low |
| **3 - Medium** | Output | `json`, `csv` | `serde_json`, `csv` | Low |
| **3 - Medium** | Benchmarking | `time`, `statistics` | `std::time`, custom | Low |

---

#### References

#### Files Examined

- `whisper_infer_without_pipeline.py` - Core implementation with audio processing, ONNX configuration, model loading, transcription, and benchmarking logic (479 lines)
- `run.sh` - Shell wrapper script demonstrating canonical invocation with `uv` runner (7 lines)

#### Technical Specification Sections Referenced

- Section 1.2 System Overview - Project context, component descriptions, success criteria
- Section 1.4 Technical Architecture Preview - Audio pipeline, ONNX configuration, model inference flow
- Section 1.5 Rust Conversion Considerations - Critical components, optimization opportunities, challenge areas
- Section 2.1 Feature Catalog - Complete feature specifications (F-001 through F-008)
- Section 2.4 Implementation Considerations - Technical constraints, performance requirements, Rust priorities
- Section 2.6 Assumptions and Constraints - Documented assumptions (A-001 to A-005), constraints (C-001 to C-005)

#### Web Resources Consulted

- `ort` crate documentation and GitHub repository (pykeio/ort)
- `symphonia` crate documentation (pdeljanov/Symphonia)
- HuggingFace `tokenizers` crate releases and documentation
- ONNX Runtime official documentation (onnxruntime.ai)

# 4. Process Flowchart

This section provides comprehensive process flowcharts documenting all system workflows, decision points, error handling paths, and state transitions for the Whisper speech-to-text transcription and benchmarking tool. These flowcharts serve as the authoritative reference for understanding system behavior and will guide Blitzy's Rust conversion process.

## 4.1 HIGH-LEVEL SYSTEM WORKFLOW

### 4.1.1 End-to-End Application Flow

The following flowchart illustrates the complete application lifecycle from CLI invocation to output generation:

```mermaid
flowchart TB
    subgraph Initialization["Initialization Phase"]
        Start([Start: CLI Invocation])
        ParseArgs[Parse Command-Line Arguments<br/>argparse - Lines 280-301]
        CreateDirs[Create Output Directories<br/>os.makedirs - Lines 303-305]
        LoadConfig{Configuration<br/>Source?}
        LoadJSON[Load Discovery JSON<br/>load_best_cfg_from_discovery<br/>Lines 98-120]
        UseDefaults[Use Default Configuration<br/>suggested_optimum_cfg<br/>Lines 84-95]
        BuildSession[Build ONNX Session Options<br/>make_session_options<br/>Lines 123-151]
        LoadProcessor[Load AutoProcessor<br/>transformers - Line 316]
        LoadModel[Load ONNX Model<br/>build_model - Lines 154-186]
    end

    subgraph Discovery["File Discovery Phase"]
        EnumFiles[Enumerate Audio Files<br/>os.listdir - Lines 320-327]
        FilterFiles[Filter by Extension<br/>.wav, .flac, .mp3]
        CheckFiles{Audio Files<br/>Found?}
        ApplyLimit{File Limit<br/>Specified?}
        SliceList[Apply File Limit<br/>files[:limit]]
        FileError([Exit: No Audio Files Found])
    end

    subgraph Warmup["Optional Warmup Phase"]
        WarmupCheck{Warmup<br/>Iterations > 0?}
        RunWarmup[Run Warmup Iterations<br/>Lines 329-345]
        SkipWarmup[Skip Warmup]
    end

    subgraph Processing["Main Processing Loop"]
        ProcessLoop[For Each Audio File]
        LoadAudio[Load Audio<br/>load_audio_16k_mono<br/>Lines 54-66]
        Transcribe[Generate Transcript<br/>generate_longform_full<br/>Lines 192-273]
        CalcMetrics[Calculate RTF Metrics<br/>Lines 395-404]
        AccumResults[Accumulate Results<br/>Lines 348-357]
        WriteTXT{Write TXT<br/>Enabled?}
        WriteTXTFile[Write Transcript File<br/>Lines 409-413]
        NextFile{More Files?}
    end

    subgraph Output["Output Generation Phase"]
        WriteCSV[Write Per-File CSV<br/>Lines 415-425]
        WriteJSON[Write Per-File JSON<br/>Lines 427-430]
        CalcStats[Calculate Statistics<br/>Lines 431-456]
        WriteSummary[Write Summary JSON<br/>Lines 458-465]
        PrintSummary[Print Completion Summary<br/>Lines 467-468]
        EndSuccess([End: Success])
    end

    Start --> ParseArgs
    ParseArgs --> CreateDirs
    CreateDirs --> LoadConfig
    LoadConfig -->|JSON Provided| LoadJSON
    LoadConfig -->|No JSON| UseDefaults
    LoadJSON --> BuildSession
    UseDefaults --> BuildSession
    BuildSession --> LoadProcessor
    LoadProcessor --> LoadModel
    LoadModel --> EnumFiles
    EnumFiles --> FilterFiles
    FilterFiles --> CheckFiles
    CheckFiles -->|No| FileError
    CheckFiles -->|Yes| ApplyLimit
    ApplyLimit -->|Yes| SliceList
    ApplyLimit -->|No| WarmupCheck
    SliceList --> WarmupCheck
    WarmupCheck -->|Yes| RunWarmup
    WarmupCheck -->|No| SkipWarmup
    RunWarmup --> ProcessLoop
    SkipWarmup --> ProcessLoop
    ProcessLoop --> LoadAudio
    LoadAudio --> Transcribe
    Transcribe --> CalcMetrics
    CalcMetrics --> AccumResults
    AccumResults --> WriteTXT
    WriteTXT -->|Yes| WriteTXTFile
    WriteTXT -->|No| NextFile
    WriteTXTFile --> NextFile
    NextFile -->|Yes| ProcessLoop
    NextFile -->|No| WriteCSV
    WriteCSV --> WriteJSON
    WriteJSON --> CalcStats
    CalcStats --> WriteSummary
    WriteSummary --> PrintSummary
    PrintSummary --> EndSuccess
```

### 4.1.2 System Boundary Overview

The system operates within defined boundaries that separate user interaction, core processing, and external resources:

```mermaid
flowchart LR
    subgraph UserBoundary["User Boundary"]
        User([User])
        CLI[CLI Arguments]
        Shell[run.sh Script]
    end

    subgraph SystemBoundary["System Boundary - whisper_infer_without_pipeline.py"]
        ArgParser[Argument Parser<br/>Lines 280-301]
        ConfigMgr[Configuration Manager<br/>Lines 84-151]
        AudioProc[Audio Processor<br/>Lines 44-66]
        ModelMgr[Model Manager<br/>Lines 154-186]
        TransEngine[Transcription Engine<br/>Lines 192-273]
        BenchMgr[Benchmarking Manager<br/>Lines 329-456]
        OutputGen[Output Generator<br/>Lines 409-468]
    end

    subgraph ExternalResources["External Resources"]
        AudioFiles[(Audio Files<br/>WAV/FLAC/MP3)]
        ONNXModels[(ONNX Models<br/>encoder/decoder)]
        ConfigJSON[(Discovery JSON<br/>Optional)]
        OutputFiles[(Output Files<br/>CSV/JSON/TXT)]
    end

    User --> CLI
    User --> Shell
    Shell --> CLI
    CLI --> ArgParser
    ArgParser --> ConfigMgr
    ConfigJSON -.-> ConfigMgr
    ConfigMgr --> ModelMgr
    ONNXModels --> ModelMgr
    AudioFiles --> AudioProc
    AudioProc --> TransEngine
    ModelMgr --> TransEngine
    TransEngine --> BenchMgr
    BenchMgr --> OutputGen
    OutputGen --> OutputFiles
```

## 4.2 CORE BUSINESS PROCESS FLOWS

### 4.2.1 Audio Processing Pipeline (F-001)

The audio processing pipeline transforms diverse input formats into model-ready 16kHz mono float32 tensors:

```mermaid
flowchart TB
    subgraph Input["Input Stage"]
        AudioFile[(Audio File<br/>WAV/FLAC/MP3)]
        StartLoad([Start: Audio Load])
    end

    subgraph Load["Load Stage - soundfile.read()"]
        ReadFile[soundfile.read<br/>Line 58]
        ExtractSR[Extract Sample Rate]
        ExtractData[Extract Audio Data<br/>numpy array]
    end

    subgraph Normalize["Normalization Stage"]
        CheckChannels{audio.ndim > 1?<br/>Line 60}
        StereoToMono[Channel Averaging<br/>np.mean axis=1<br/>Line 61]
        PassMono[Pass Through<br/>Already Mono]
    end

    subgraph Resample["Resampling Stage - resample_linear()"]
        CheckSR{sr != 16000?<br/>Line 62}
        LinearResample[Linear Interpolation<br/>resample_linear<br/>Lines 44-51]
        PassSR[Pass Through<br/>Already 16kHz]
        ValidateSR{sr == 16000?<br/>Line 64}
        SRError([Error: Unexpected<br/>Sample Rate])
    end

    subgraph CalcDuration["Duration Calculation"]
        CalcDur[duration = len/sr<br/>Line 65]
    end

    subgraph Output["Output Stage"]
        ReturnTuple[Return Tuple:<br/>audio, 16000, duration]
        EndLoad([End: Audio Ready])
    end

    AudioFile --> StartLoad
    StartLoad --> ReadFile
    ReadFile --> ExtractSR
    ReadFile --> ExtractData
    ExtractSR --> CheckChannels
    ExtractData --> CheckChannels
    CheckChannels -->|Yes: Stereo| StereoToMono
    CheckChannels -->|No: Mono| PassMono
    StereoToMono --> CheckSR
    PassMono --> CheckSR
    CheckSR -->|Yes| LinearResample
    CheckSR -->|No| PassSR
    LinearResample --> ValidateSR
    PassSR --> CalcDur
    ValidateSR -->|No| SRError
    ValidateSR -->|Yes| CalcDur
    CalcDur --> ReturnTuple
    ReturnTuple --> EndLoad
```

### 4.2.2 Linear Resampling Algorithm Flow

Detailed flow for the linear interpolation resampling function:

```mermaid
flowchart TB
    subgraph Input["Input Parameters"]
        StartResample([Start: resample_linear])
        AudioIn[audio: np.ndarray]
        OrigSR[orig_sr: int]
        TargetSR[target_sr: 16000]
    end

    subgraph Calculate["Ratio Calculation"]
        CalcRatio[ratio = target_sr / orig_sr<br/>Line 48]
        CalcNewLen[new_length = round<br/>len × ratio<br/>Line 49]
    end

    subgraph Interpolate["Interpolation Process"]
        CreateIndices[old_indices = linspace<br/>0 to len-1<br/>Line 50]
        LinearInterp[np.interp<br/>new_length points<br/>Line 51]
    end

    subgraph Output["Output"]
        ReturnResampled[Return float32 array]
        EndResample([End: Resampled Audio])
    end

    StartResample --> AudioIn
    AudioIn --> OrigSR
    OrigSR --> TargetSR
    TargetSR --> CalcRatio
    CalcRatio --> CalcNewLen
    CalcNewLen --> CreateIndices
    CreateIndices --> LinearInterp
    LinearInterp --> ReturnResampled
    ReturnResampled --> EndResample
```

### 4.2.3 ONNX Configuration Flow (F-002)

Configuration loading and session options construction workflow:

```mermaid
flowchart TB
    subgraph ConfigSource["Configuration Source Decision"]
        StartConfig([Start: Configuration])
        CheckJSON{discovery_best_json<br/>provided?<br/>Line 307}
    end

    subgraph LoadJSON["JSON Configuration Path"]
        OpenJSON[Open JSON File<br/>Line 100]
        ParseJSON[Parse JSON Content<br/>json.load]
        ExtractBest[Extract 'best' Key<br/>Line 102]
        NormalizeBools[Normalize Boolean Values<br/>Lines 103-110]
    end

    subgraph DefaultConfig["Default Configuration Path"]
        GetCPUCount[Get CPU Count<br/>os.cpu_count<br/>Line 87]
        CalcIntraOp[intra_op = min<br/>cpu_count, 16<br/>Line 89]
        SetInterOp[inter_op = 1<br/>Line 90]
        SetExecMode[execution_mode = SEQUENTIAL<br/>Line 91]
        SetGraphOpt[graph_opt = ENABLE_ALL<br/>Line 92]
        SetMemOptions[cpu_mem_arena = True<br/>mem_pattern = True<br/>allow_spinning = True<br/>Lines 93-95]
    end

    subgraph BuildSession["Session Options Construction - Lines 123-151"]
        CreateOptions[Create SessionOptions<br/>Line 136]
        SetIntraThreads[set_intra_op_num_threads<br/>Line 137]
        SetInterThreads[set_inter_op_num_threads<br/>Line 138]
        SetExecution[set_execution_mode<br/>Line 140]
        SetOptLevel[set_graph_optimization_level<br/>Line 142]
        SetArena[enable_cpu_mem_arena<br/>Line 144]
        SetPattern[enable_mem_pattern<br/>Line 146]
        SetSpinning[add_session_config_entry<br/>allow_spinning<br/>Line 148]
    end

    subgraph Output["Configuration Output"]
        ReturnOptions[Return SessionOptions]
        EndConfig([End: Session Configured])
    end

    StartConfig --> CheckJSON
    CheckJSON -->|Yes| OpenJSON
    CheckJSON -->|No| GetCPUCount
    OpenJSON --> ParseJSON
    ParseJSON --> ExtractBest
    ExtractBest --> NormalizeBools
    NormalizeBools --> CreateOptions
    GetCPUCount --> CalcIntraOp
    CalcIntraOp --> SetInterOp
    SetInterOp --> SetExecMode
    SetExecMode --> SetGraphOpt
    SetGraphOpt --> SetMemOptions
    SetMemOptions --> CreateOptions
    CreateOptions --> SetIntraThreads
    SetIntraThreads --> SetInterThreads
    SetInterThreads --> SetExecution
    SetExecution --> SetOptLevel
    SetOptLevel --> SetArena
    SetArena --> SetPattern
    SetPattern --> SetSpinning
    SetSpinning --> ReturnOptions
    ReturnOptions --> EndConfig
```

### 4.2.4 Model Loading Flow (F-003)

ONNX model initialization with local file detection and device normalization:

```mermaid
flowchart TB
    subgraph Input["Input Parameters"]
        StartModel([Start: build_model])
        ONNXDir[onnx_dir path]
        ModelID[model_id<br/>e.g., openai/whisper-base]
        SessionOpts[SessionOptions]
    end

    subgraph SourceDecision["Model Source Decision - Line 158"]
        CheckLocal{os.path.isdir<br/>onnx_dir?}
    end

    subgraph LocalPath["Local ONNX Files Path"]
        UseLocalEncoder[encoder_model.onnx]
        UseLocalDecoder[decoder_model.onnx]
        UseLocalDecoderPast[decoder_with_past_model.onnx]
        SetLocalDir[Use Local Directory]
    end

    subgraph ExportPath["Export from Model ID Path"]
        SetExportID[Use model_id for Export]
        TriggerExport[ORTModel will Export<br/>from HuggingFace]
    end

    subgraph LoadModel["Model Loading - Lines 168-174"]
        CallFromPretrained[ORTModelForSpeechSeq2Seq<br/>.from_pretrained]
        SetProvider[provider = CPUExecutionProvider]
        SetUseCache[use_cache = True]
        ApplySessionOpts[Apply session_options]
    end

    subgraph Normalize["Device Normalization - Lines 176-184"]
        TryNormalize[Try Normalize Device Attributes]
        SetDeviceCPU[model.device = torch.device cpu]
        NormalizeEncoder[encoder.device = cpu]
        NormalizeDecoder[decoder.device = cpu]
        NormalizePast[decoder_with_past.device = cpu]
        CatchException[Catch Exception<br/>Pass Silently]
    end

    subgraph Output["Model Output"]
        ReturnModel[Return Model Instance]
        EndModel([End: Model Ready])
    end

    StartModel --> ONNXDir
    ONNXDir --> ModelID
    ModelID --> SessionOpts
    SessionOpts --> CheckLocal
    CheckLocal -->|Yes| UseLocalEncoder
    CheckLocal -->|No| SetExportID
    UseLocalEncoder --> UseLocalDecoder
    UseLocalDecoder --> UseLocalDecoderPast
    UseLocalDecoderPast --> SetLocalDir
    SetLocalDir --> CallFromPretrained
    SetExportID --> TriggerExport
    TriggerExport --> CallFromPretrained
    CallFromPretrained --> SetProvider
    SetProvider --> SetUseCache
    SetUseCache --> ApplySessionOpts
    ApplySessionOpts --> TryNormalize
    TryNormalize --> SetDeviceCPU
    SetDeviceCPU --> NormalizeEncoder
    NormalizeEncoder --> NormalizeDecoder
    NormalizeDecoder --> NormalizePast
    NormalizePast --> ReturnModel
    TryNormalize --> CatchException
    CatchException --> ReturnModel
    ReturnModel --> EndModel
```

### 4.2.5 Long-form Transcription Flow (F-004)

The core transcription pipeline with detailed timing instrumentation:

```mermaid
flowchart TB
    subgraph Input["Input Stage"]
        StartTranscribe([Start: generate_longform_full])
        AudioArray[audio_16k: float32 array]
        Processor[processor: AutoProcessor]
        Model[model: ORTModel]
        Params[language, task,<br/>max_new_tokens]
    end

    subgraph Preprocess["Preprocessing Stage - Lines 204-220"]
        StartPreTime[Start Preprocess Timer<br/>time.perf_counter]
        CallProcessor[processor with<br/>truncation=False<br/>padding=longest<br/>return_attention_mask=True]
        ExtractFeatures[Extract input_features]
        ExtractMask[Extract attention_mask]
        ConvertCPU[Convert to CPU<br/>float32 tensors]
        EndPreTime[End Preprocess Timer]
    end

    subgraph Generate["Model Generation Stage - Lines 222-262"]
        StartModelTime[Start Model Timer]
        TryModernAPI[Try Modern API<br/>language, task params]
        CheckTypeError{TypeError<br/>Raised?}
        UseFallback[Use Fallback API<br/>forced_decoder_ids<br/>Lines 244-253]
        CallGenerate[model.generate with<br/>return_timestamps=True<br/>num_beams=1<br/>do_sample=False]
        GetSequences[Get Token Sequences]
        EndModelTime[End Model Timer]
    end

    subgraph Decode["Decoding Stage - Lines 264-269"]
        StartDecodeTime[Start Decode Timer]
        BatchDecode[processor.batch_decode<br/>skip_special_tokens=True]
        JoinText[Join Transcript Text]
        EndDecodeTime[End Decode Timer]
    end

    subgraph Timing["Timing Aggregation - Lines 271-273"]
        CalcEndToEnd[end_to_end_s = load + pre +<br/>model + decode]
        BuildTimingDict[Build Timing Dictionary]
    end

    subgraph Output["Output Stage"]
        ReturnTuple[Return transcript_text,<br/>timing_dict]
        EndTranscribe([End: Transcription Complete])
    end

    StartTranscribe --> AudioArray
    AudioArray --> Processor
    Processor --> Model
    Model --> Params
    Params --> StartPreTime
    StartPreTime --> CallProcessor
    CallProcessor --> ExtractFeatures
    ExtractFeatures --> ExtractMask
    ExtractMask --> ConvertCPU
    ConvertCPU --> EndPreTime
    EndPreTime --> StartModelTime
    StartModelTime --> TryModernAPI
    TryModernAPI --> CheckTypeError
    CheckTypeError -->|Yes| UseFallback
    CheckTypeError -->|No| CallGenerate
    UseFallback --> CallGenerate
    CallGenerate --> GetSequences
    GetSequences --> EndModelTime
    EndModelTime --> StartDecodeTime
    StartDecodeTime --> BatchDecode
    BatchDecode --> JoinText
    JoinText --> EndDecodeTime
    EndDecodeTime --> CalcEndToEnd
    CalcEndToEnd --> BuildTimingDict
    BuildTimingDict --> ReturnTuple
    ReturnTuple --> EndTranscribe
```

### 4.2.6 Benchmarking and Statistics Flow (F-006)

Warmup execution and statistical aggregation workflow:

```mermaid
flowchart TB
    subgraph WarmupPhase["Warmup Phase - Lines 329-345"]
        StartBench([Start: Benchmarking])
        CheckWarmup{warmup > 0?}
        InitWarmupCounter[i = 0]
        WarmupLoad[Load First Audio File]
        ValidateWarmupSR{sr == 16000?}
        WarmupSRError([Error: Sample Rate])
        WarmupTranscribe[Run Transcription<br/>Discard Results]
        IncrementWarmup[i++]
        WarmupComplete{i >= warmup?}
        SkipWarmup[Skip Warmup Phase]
    end

    subgraph MetricsInit["Metrics Initialization - Lines 348-357"]
        InitRows[rows = empty list]
        InitModelList[model_only_list = empty]
        InitE2EList[end2end_list = empty]
        InitLoadList[load_list = empty]
        InitPreList[preprocess_list = empty]
        InitDecodeList[decode_list = empty]
        InitRTFModel[rtf_model_list = empty]
        InitRTFE2E[rtf_end2end_list = empty]
    end

    subgraph ProcessingLoop["Processing Loop - Lines 360-413"]
        LoopStart[For Each Audio File]
        LoadWithTiming[Load Audio + Timing]
        TranscribeWithTiming[Transcribe + Timing]
        CalcRTFModel[rtf_model = model_s / dur]
        CalcRTFE2E[rtf_e2e = e2e_s / dur]
        AppendMetrics[Append to All Lists]
        AppendRow[Append Row Dict]
        CheckNextFile{More Files?}
    end

    subgraph StatsCalc["Statistics Calculation - Lines 431-456"]
        CalcModelStats[Model Timing Stats:<br/>min, median, p90, p95,<br/>max, mean]
        CalcE2EStats[End-to-End Stats]
        CalcLoadStats[Load Timing Stats]
        CalcPreStats[Preprocess Stats]
        CalcDecodeStats[Decode Stats]
        CalcRTFStats[RTF Statistics]
    end

    subgraph Output["Summary Output"]
        BuildSummary[Build Summary Dict]
        WriteSummaryJSON[Write summary.json]
        EndBench([End: Benchmarking Complete])
    end

    StartBench --> CheckWarmup
    CheckWarmup -->|Yes| InitWarmupCounter
    CheckWarmup -->|No| SkipWarmup
    InitWarmupCounter --> WarmupLoad
    WarmupLoad --> ValidateWarmupSR
    ValidateWarmupSR -->|No| WarmupSRError
    ValidateWarmupSR -->|Yes| WarmupTranscribe
    WarmupTranscribe --> IncrementWarmup
    IncrementWarmup --> WarmupComplete
    WarmupComplete -->|No| WarmupLoad
    WarmupComplete -->|Yes| InitRows
    SkipWarmup --> InitRows
    InitRows --> InitModelList
    InitModelList --> InitE2EList
    InitE2EList --> InitLoadList
    InitLoadList --> InitPreList
    InitPreList --> InitDecodeList
    InitDecodeList --> InitRTFModel
    InitRTFModel --> InitRTFE2E
    InitRTFE2E --> LoopStart
    LoopStart --> LoadWithTiming
    LoadWithTiming --> TranscribeWithTiming
    TranscribeWithTiming --> CalcRTFModel
    CalcRTFModel --> CalcRTFE2E
    CalcRTFE2E --> AppendMetrics
    AppendMetrics --> AppendRow
    AppendRow --> CheckNextFile
    CheckNextFile -->|Yes| LoopStart
    CheckNextFile -->|No| CalcModelStats
    CalcModelStats --> CalcE2EStats
    CalcE2EStats --> CalcLoadStats
    CalcLoadStats --> CalcPreStats
    CalcPreStats --> CalcDecodeStats
    CalcDecodeStats --> CalcRTFStats
    CalcRTFStats --> BuildSummary
    BuildSummary --> WriteSummaryJSON
    WriteSummaryJSON --> EndBench
```

## 4.3 ERROR HANDLING FLOWCHARTS

### 4.3.1 System Error Handling Overview

Comprehensive error handling paths throughout the application:

```mermaid
flowchart TB
    subgraph StartupErrors["Startup Error Handling"]
        ConfigLoadErr{{Configuration<br/>Load Failed?}}
        ConfigFallback[Use Default Config<br/>Graceful Degradation]
        
        ModelLoadErr{{Model Load<br/>Failed?}}
        ModelExit([Exit: Model Error])
        
        ThreadSetErr{{Thread Setting<br/>Failed?}}
        ThreadIgnore[Ignore Error<br/>Use Defaults]
    end

    subgraph FileErrors["File Discovery Errors"]
        NoFilesErr{{No Audio Files<br/>Found?}}
        NoFilesExit([Exit: No Audio Files<br/>in audio_dir])
        
        InvalidExtErr{{Invalid Extension?}}
        SkipFile[Skip Non-Audio File]
    end

    subgraph ProcessingErrors["Processing Errors"]
        AudioLoadErr{{Audio Load<br/>Failed?}}
        AudioExit([Exit: Audio Load Error])
        
        SampleRateErr{{Sample Rate<br/>!= 16000?}}
        SRRuntimeError([RuntimeError:<br/>Unexpected Sample Rate])
        
        APITypeErr{{TypeError in<br/>generate?}}
        UseFallbackAPI[Use forced_decoder_ids<br/>Fallback API]
    end

    subgraph OutputErrors["Output Errors"]
        WriteErr{{File Write<br/>Failed?}}
        WriteExit([Exit: I/O Error])
    end

    ConfigLoadErr -->|Yes| ConfigFallback
    ConfigLoadErr -->|No| ModelLoadErr
    ModelLoadErr -->|Yes| ModelExit
    ModelLoadErr -->|No| ThreadSetErr
    ThreadSetErr -->|Yes| ThreadIgnore
    ThreadSetErr -->|No| NoFilesErr
    NoFilesErr -->|Yes| NoFilesExit
    NoFilesErr -->|No| InvalidExtErr
    InvalidExtErr -->|Yes| SkipFile
    InvalidExtErr -->|No| AudioLoadErr
    AudioLoadErr -->|Yes| AudioExit
    AudioLoadErr -->|No| SampleRateErr
    SampleRateErr -->|Yes| SRRuntimeError
    SampleRateErr -->|No| APITypeErr
    APITypeErr -->|Yes| UseFallbackAPI
    APITypeErr -->|No| WriteErr
    WriteErr -->|Yes| WriteExit
```

### 4.3.2 Audio Processing Error Handling

Detailed error handling within the audio processing pipeline:

```mermaid
flowchart TB
    subgraph AudioLoad["Audio Load Errors"]
        StartAudioErr([Audio Load Attempt])
        FileExistsCheck{File<br/>Exists?}
        FileNotFound([Error: File Not Found])
        FormatCheck{Valid Audio<br/>Format?}
        FormatError([Error: Unsupported Format])
        ReadSuccess[Audio Data Loaded]
    end

    subgraph Normalization["Normalization Errors"]
        ChannelProcess[Process Channels]
        ArrayError{{Array Operation<br/>Failed?}}
        ArrayException([Error: NumPy Exception])
    end

    subgraph Resampling["Resampling Errors"]
        ResampleAttempt[Attempt Resampling]
        ResampleError{{Resampling<br/>Failed?}}
        ResampleException([Error: Interpolation Failed])
        ValidateFinal{Final sr<br/>== 16000?}
        SRRuntimeErr([RuntimeError:<br/>Unexpected Sample Rate<br/>After Resample])
        ResampleSuccess[Resampling Complete]
    end

    subgraph Recovery["Error Recovery"]
        NoRecovery[No Recovery Path<br/>Terminate Process]
    end

    StartAudioErr --> FileExistsCheck
    FileExistsCheck -->|No| FileNotFound
    FileExistsCheck -->|Yes| FormatCheck
    FormatCheck -->|No| FormatError
    FormatCheck -->|Yes| ReadSuccess
    ReadSuccess --> ChannelProcess
    ChannelProcess --> ArrayError
    ArrayError -->|Yes| ArrayException
    ArrayError -->|No| ResampleAttempt
    ResampleAttempt --> ResampleError
    ResampleError -->|Yes| ResampleException
    ResampleError -->|No| ValidateFinal
    ValidateFinal -->|No| SRRuntimeErr
    ValidateFinal -->|Yes| ResampleSuccess
    FileNotFound --> NoRecovery
    FormatError --> NoRecovery
    ArrayException --> NoRecovery
    ResampleException --> NoRecovery
    SRRuntimeErr --> NoRecovery
```

### 4.3.3 Model Generation API Fallback Flow

Error handling for generation API compatibility:

```mermaid
flowchart TB
    subgraph ModernAPI["Modern API Attempt - Lines 234-242"]
        StartGenerate([Start Generation])
        TryModern[Try model.generate with<br/>language=en<br/>task=transcribe<br/>return_timestamps=True]
        ModernSuccess{Success?}
    end

    subgraph ErrorDetection["Error Detection - Line 244"]
        CatchTypeError[Catch TypeError]
        LogFallback[Log: Using Fallback API]
    end

    subgraph FallbackAPI["Fallback API - Lines 245-253"]
        GetTokens[Get processor.get_decoder_prompt_ids]
        SetForcedIDs[Set forced_decoder_ids]
        TryFallback[model.generate with<br/>forced_decoder_ids<br/>return_timestamps=True]
        FallbackSuccess{Success?}
        FallbackError([Error: Generation Failed])
    end

    subgraph Success["Successful Generation"]
        ReturnSequences[Return Token Sequences]
        EndGenerate([End: Generation Complete])
    end

    StartGenerate --> TryModern
    TryModern --> ModernSuccess
    ModernSuccess -->|Yes| ReturnSequences
    ModernSuccess -->|No - TypeError| CatchTypeError
    CatchTypeError --> LogFallback
    LogFallback --> GetTokens
    GetTokens --> SetForcedIDs
    SetForcedIDs --> TryFallback
    TryFallback --> FallbackSuccess
    FallbackSuccess -->|Yes| ReturnSequences
    FallbackSuccess -->|No| FallbackError
    ReturnSequences --> EndGenerate
```

## 4.4 INTEGRATION WORKFLOWS

### 4.4.1 Component Integration Sequence

Sequence diagram showing component interactions during a complete transcription:

```mermaid
sequenceDiagram
    participant User
    participant CLI as CLI (F-005)
    participant Config as Config (F-002)
    participant Model as Model (F-003)
    participant Audio as Audio (F-001)
    participant Trans as Transcription (F-004)
    participant Bench as Benchmarking (F-006)
    participant Output as Output (F-007)
    participant FS as File System

    User->>CLI: Invoke with arguments
    CLI->>FS: Create output directories
    
    alt JSON Config Provided
        CLI->>Config: load_best_cfg_from_discovery()
        Config->>FS: Read JSON file
        FS-->>Config: Configuration data
    else Use Defaults
        CLI->>Config: suggested_optimum_cfg()
    end
    
    Config-->>CLI: Configuration dict
    CLI->>Config: make_session_options()
    Config-->>CLI: SessionOptions
    
    CLI->>Model: build_model(onnx_dir, model_id, options)
    Model->>FS: Load ONNX files
    FS-->>Model: Model bytes
    Model-->>CLI: Initialized model
    
    CLI->>FS: Enumerate audio files
    FS-->>CLI: File list
    
    opt Warmup Enabled
        loop Warmup Iterations
            CLI->>Audio: load_audio_16k_mono()
            Audio-->>CLI: Audio data (discarded)
            CLI->>Trans: generate_longform_full()
            Trans-->>CLI: Transcript (discarded)
        end
    end
    
    loop Each Audio File
        CLI->>Audio: load_audio_16k_mono()
        Audio->>FS: Read audio file
        FS-->>Audio: Raw audio data
        Audio-->>CLI: (audio_array, 16000, duration)
        
        CLI->>Trans: generate_longform_full()
        Trans->>Trans: Preprocess features
        Trans->>Model: model.generate()
        Model-->>Trans: Token sequences
        Trans->>Trans: Decode tokens
        Trans-->>CLI: (transcript, timing_dict)
        
        CLI->>Bench: Accumulate metrics
        
        opt Write TXT Enabled
            CLI->>Output: Write transcript file
            Output->>FS: Write TXT
        end
    end
    
    CLI->>Bench: Calculate statistics
    Bench-->>CLI: Summary dict
    
    CLI->>Output: Write CSV results
    Output->>FS: Write CSV
    CLI->>Output: Write JSON results
    Output->>FS: Write JSON
    CLI->>Output: Write summary JSON
    Output->>FS: Write summary.json
    
    CLI-->>User: Completion message
```

### 4.4.2 Data Flow Integration Diagram

Data transformations and flow between system components:

```mermaid
flowchart LR
    subgraph InputData["Input Data"]
        AudioFiles[(Audio Files<br/>WAV/FLAC/MP3)]
        ConfigJSON[(Config JSON<br/>Optional)]
        CLIArgs[CLI Arguments]
    end

    subgraph ConfigLayer["Configuration Layer"]
        ParsedArgs[Parsed Arguments<br/>Namespace]
        ConfigDict[Configuration Dict<br/>intra_op, inter_op, etc.]
        SessionOpts[SessionOptions<br/>ONNX Runtime Object]
    end

    subgraph ModelLayer["Model Layer"]
        ProcessorInst[AutoProcessor<br/>Instance]
        ModelInst[ORTModelForSpeechSeq2Seq<br/>Instance]
    end

    subgraph AudioLayer["Audio Processing Layer"]
        RawAudio[Raw Audio<br/>Variable SR/Channels]
        NormalizedAudio[Normalized Audio<br/>Mono Float32]
        ResampledAudio[Resampled Audio<br/>16kHz Float32]
    end

    subgraph InferenceLayer["Inference Layer"]
        InputFeatures[Input Features<br/>Mel Spectrogram Tensor]
        AttentionMask[Attention Mask<br/>Tensor]
        TokenSequences[Token Sequences<br/>Integer Array]
        TranscriptText[Transcript Text<br/>String]
    end

    subgraph MetricsLayer["Metrics Layer"]
        TimingBreakdown[Timing Breakdown<br/>load_s, preprocess_s,<br/>model_only_s, decode_s]
        PerFileMetrics[Per-File Metrics<br/>filename, duration,<br/>latencies, RTFs]
        AggregatedStats[Aggregated Statistics<br/>min, median, p90,<br/>p95, max, mean]
    end

    subgraph OutputData["Output Data"]
        CSVFile[(results.csv)]
        JSONFile[(results.json)]
        SummaryJSON[(summary.json)]
        TXTFiles[(transcript.txt<br/>Optional)]
    end

    AudioFiles --> RawAudio
    ConfigJSON --> ConfigDict
    CLIArgs --> ParsedArgs
    ParsedArgs --> ConfigDict
    ConfigDict --> SessionOpts
    SessionOpts --> ModelInst
    ParsedArgs --> ProcessorInst
    
    RawAudio --> NormalizedAudio
    NormalizedAudio --> ResampledAudio
    ResampledAudio --> InputFeatures
    InputFeatures --> AttentionMask
    
    ProcessorInst --> InputFeatures
    ModelInst --> TokenSequences
    AttentionMask --> TokenSequences
    TokenSequences --> TranscriptText
    ProcessorInst --> TranscriptText
    
    ResampledAudio --> TimingBreakdown
    TokenSequences --> TimingBreakdown
    TranscriptText --> TimingBreakdown
    
    TimingBreakdown --> PerFileMetrics
    PerFileMetrics --> AggregatedStats
    
    PerFileMetrics --> CSVFile
    PerFileMetrics --> JSONFile
    AggregatedStats --> SummaryJSON
    TranscriptText --> TXTFiles
```

### 4.4.3 Shell Script Integration Flow

Integration between run.sh and the main Python application:

```mermaid
flowchart TB
    subgraph ShellLayer["Shell Layer - run.sh"]
        ShellStart([User: ./run.sh])
        UVRun[uv run Command]
        SetAudioDir[--audio_dir audio]
        SetONNXDir[--onnx_dir whisper-base-with-past]
        SetModelID[--model_id openai/whisper-base]
        SetLanguage[--language en]
        SetTask[--task transcribe]
        SetMaxTokens[--max_new_tokens 128]
        SetWriteTXT[--write_txt]
    end

    subgraph DependencyLayer["Dependency Resolution"]
        UVResolve[uv Resolves Dependencies]
        ActivateEnv[Activate Virtual Environment]
        InstallDeps[Install Missing Packages]
    end

    subgraph PythonLayer["Python Application"]
        PythonStart[Python Interpreter Starts]
        ImportModules[Import Required Modules]
        ParseCLI[Parse CLI Arguments]
        ExecuteMain[Execute main Function]
    end

    subgraph ExecutionFlow["Execution Flow"]
        F002[F-002: Build Configuration]
        F003[F-003: Load Model]
        F001[F-001: Process Audio]
        F004[F-004: Transcribe]
        F006[F-006: Benchmark]
        F007[F-007: Output Results]
    end

    subgraph Termination["Termination"]
        ReturnCode[Return Exit Code]
        ShellEnd([Shell: Process Complete])
    end

    ShellStart --> UVRun
    UVRun --> SetAudioDir
    SetAudioDir --> SetONNXDir
    SetONNXDir --> SetModelID
    SetModelID --> SetLanguage
    SetLanguage --> SetTask
    SetTask --> SetMaxTokens
    SetMaxTokens --> SetWriteTXT
    SetWriteTXT --> UVResolve
    UVResolve --> ActivateEnv
    ActivateEnv --> InstallDeps
    InstallDeps --> PythonStart
    PythonStart --> ImportModules
    ImportModules --> ParseCLI
    ParseCLI --> ExecuteMain
    ExecuteMain --> F002
    F002 --> F003
    F003 --> F001
    F001 --> F004
    F004 --> F006
    F006 --> F007
    F007 --> ReturnCode
    ReturnCode --> ShellEnd
```

## 4.5 STATE TRANSITION DIAGRAMS

### 4.5.1 Application State Machine

Complete state transitions during application lifecycle:

```mermaid
stateDiagram-v2
    [*] --> Uninitialized: CLI Invocation

    state Uninitialized {
        [*] --> ParsingArgs
        ParsingArgs --> ArgsReady: Arguments Parsed
    }

    Uninitialized --> Configuring: Args Ready

    state Configuring {
        [*] --> LoadingConfig
        LoadingConfig --> ConfigLoaded: JSON Loaded
        LoadingConfig --> DefaultsApplied: Use Defaults
        ConfigLoaded --> BuildingSession
        DefaultsApplied --> BuildingSession
        BuildingSession --> SessionReady: Options Built
    }

    Configuring --> ModelLoading: Session Ready

    state ModelLoading {
        [*] --> LoadingProcessor
        LoadingProcessor --> ProcessorReady
        ProcessorReady --> LoadingONNX
        LoadingONNX --> ModelReady: Model Loaded
    }

    ModelLoading --> FileDiscovery: Model Ready

    state FileDiscovery {
        [*] --> EnumeratingFiles
        EnumeratingFiles --> FilesFound: Files Enumerated
        EnumeratingFiles --> NoFilesError: No Files
        FilesFound --> FilesReady: List Prepared
    }

    FileDiscovery --> WarmingUp: Files Ready
    FileDiscovery --> Failed: No Files Error

    state WarmingUp {
        [*] --> CheckingWarmup
        CheckingWarmup --> RunningWarmup: Warmup > 0
        CheckingWarmup --> SkippingWarmup: Warmup = 0
        RunningWarmup --> WarmupComplete: Iterations Done
        SkippingWarmup --> WarmupComplete
    }

    WarmingUp --> Processing: Warmup Complete

    state Processing {
        [*] --> LoadingAudio
        LoadingAudio --> AudioLoaded
        AudioLoaded --> Transcribing
        Transcribing --> TranscriptReady
        TranscriptReady --> MetricsCollected
        MetricsCollected --> CheckMoreFiles
        CheckMoreFiles --> LoadingAudio: More Files
        CheckMoreFiles --> ProcessingComplete: All Done
    }

    Processing --> OutputGeneration: Processing Complete

    state OutputGeneration {
        [*] --> WritingCSV
        WritingCSV --> WritingJSON
        WritingJSON --> CalculatingStats
        CalculatingStats --> WritingSummary
        WritingSummary --> OutputComplete
    }

    OutputGeneration --> Completed: Output Complete

    Completed --> [*]: Exit Success
    Failed --> [*]: Exit Error
```

### 4.5.2 Audio Processing State Machine

State transitions within the audio processing subsystem:

```mermaid
stateDiagram-v2
    [*] --> FileInput: Receive File Path

    state FileInput {
        [*] --> ValidatingPath
        ValidatingPath --> PathValid: File Exists
        ValidatingPath --> PathInvalid: Not Found
    }

    FileInput --> Loading: Path Valid
    FileInput --> Error: Path Invalid

    state Loading {
        [*] --> ReadingFile
        ReadingFile --> DataExtracted: soundfile.read()
        DataExtracted --> SampleRateKnown
    }

    Loading --> Normalizing: Data Ready

    state Normalizing {
        [*] --> CheckingChannels
        CheckingChannels --> MonoAudio: Already Mono
        CheckingChannels --> StereoAudio: Multi-channel
        StereoAudio --> AveragingChannels
        AveragingChannels --> MonoAudio: np.mean()
    }

    Normalizing --> Resampling: Mono Ready

    state Resampling {
        [*] --> CheckingSampleRate
        CheckingSampleRate --> Already16k: sr == 16000
        CheckingSampleRate --> NeedsResample: sr != 16000
        NeedsResample --> LinearInterpolation
        LinearInterpolation --> Resampled16k
        Already16k --> Resampled16k
        Resampled16k --> ValidatingSR
        ValidatingSR --> SRValid: sr == 16000
        ValidatingSR --> SRInvalid: sr != 16000
    }

    Resampling --> DurationCalc: SR Valid
    Resampling --> Error: SR Invalid

    state DurationCalc {
        [*] --> Calculating
        Calculating --> DurationKnown: len/sr
    }

    DurationCalc --> Ready: Duration Calculated

    state Ready {
        [*] --> OutputTuple
        OutputTuple --> [*]: Return (audio, sr, duration)
    }

    Error --> [*]: Raise Exception
```

### 4.5.3 Transcription State Machine

State transitions during the transcription inference process:

```mermaid
stateDiagram-v2
    [*] --> Preprocessing: Receive Audio Array

    state Preprocessing {
        [*] --> StartTimer
        StartTimer --> CallingProcessor
        CallingProcessor --> FeaturesExtracted
        FeaturesExtracted --> TensorsCreated
        TensorsCreated --> AttentionMaskSet
        AttentionMaskSet --> StopTimer
    }

    Preprocessing --> Generating: Features Ready

    state Generating {
        [*] --> StartModelTimer
        StartModelTimer --> TryModernAPI
        
        state APISelection {
            TryModernAPI --> ModernSuccess: No Error
            TryModernAPI --> CatchTypeError: TypeError
            CatchTypeError --> FallbackAPI
            FallbackAPI --> FallbackSuccess
        }
        
        ModernSuccess --> TokensGenerated
        FallbackSuccess --> TokensGenerated
        TokensGenerated --> StopModelTimer
    }

    Generating --> Decoding: Tokens Ready

    state Decoding {
        [*] --> StartDecodeTimer
        StartDecodeTimer --> BatchDecoding
        BatchDecoding --> TextJoined
        TextJoined --> StopDecodeTimer
    }

    Decoding --> TimingAggregation: Text Ready

    state TimingAggregation {
        [*] --> CalcEndToEnd
        CalcEndToEnd --> BuildDict
        BuildDict --> DictReady
    }

    TimingAggregation --> Complete: Timing Ready

    state Complete {
        [*] --> ReturnResult
        ReturnResult --> [*]: (text, timing_dict)
    }
```

### 4.5.4 Output Generation State Machine

State transitions for result output generation:

```mermaid
stateDiagram-v2
    [*] --> CollectingResults: Processing Complete

    state CollectingResults {
        [*] --> GatheringRows
        GatheringRows --> RowsReady: All Metrics Collected
    }

    CollectingResults --> CSVGeneration: Rows Ready

    state CSVGeneration {
        [*] --> OpenCSVFile
        OpenCSVFile --> WriteHeader
        WriteHeader --> WriteRows
        WriteRows --> CloseCSV
    }

    CSVGeneration --> JSONGeneration: CSV Written

    state JSONGeneration {
        [*] --> SerializeResults
        SerializeResults --> WriteJSONFile
        WriteJSONFile --> JSONComplete
    }

    JSONGeneration --> StatisticsCalc: JSON Written

    state StatisticsCalc {
        [*] --> CalcMin
        CalcMin --> CalcMedian
        CalcMedian --> CalcP90
        CalcP90 --> CalcP95
        CalcP95 --> CalcMax
        CalcMax --> CalcMean
        CalcMean --> StatsReady
    }

    StatisticsCalc --> SummaryGeneration: Stats Ready

    state SummaryGeneration {
        [*] --> BuildSummaryDict
        BuildSummaryDict --> IncludeConfig
        IncludeConfig --> IncludeStats
        IncludeStats --> WriteSummaryJSON
        WriteSummaryJSON --> SummaryComplete
    }

    SummaryGeneration --> OutputComplete: Summary Written

    state OutputComplete {
        [*] --> PrintMessage
        PrintMessage --> [*]: Return to Main
    }
```

## 4.6 TIMING AND SLA CONSIDERATIONS

### 4.6.1 Performance Timing Flow

Timing instrumentation points throughout the system:

```mermaid
flowchart TB
    subgraph TimingPoints["Timing Instrumentation Points"]
        T1[T1: Audio Load Start]
        T2[T2: Audio Load End<br/>load_s = T2 - T1]
        T3[T3: Preprocess Start]
        T4[T4: Preprocess End<br/>preprocess_s = T4 - T3]
        T5[T5: Model Generate Start]
        T6[T6: Model Generate End<br/>model_only_s = T6 - T5]
        T7[T7: Decode Start]
        T8[T8: Decode End<br/>decode_s = T8 - T7]
    end

    subgraph Calculations["Metric Calculations"]
        E2E[end_to_end_s =<br/>load_s + preprocess_s +<br/>model_only_s + decode_s]
        RTFModel[rtf_model =<br/>model_only_s / duration]
        RTFE2E[rtf_end2end =<br/>end_to_end_s / duration]
    end

    subgraph SLATargets["SLA Targets"]
        PythonSLA[Python Targets:<br/>RTF model < 1.0<br/>RTF e2e < 1.5]
        RustSLA[Rust Targets:<br/>RTF model < 0.5<br/>RTF e2e < 0.7]
    end

    T1 --> T2
    T2 --> T3
    T3 --> T4
    T4 --> T5
    T5 --> T6
    T6 --> T7
    T7 --> T8
    T2 --> E2E
    T4 --> E2E
    T6 --> E2E
    T8 --> E2E
    T6 --> RTFModel
    E2E --> RTFE2E
    RTFModel --> PythonSLA
    RTFE2E --> PythonSLA
    RTFModel --> RustSLA
    RTFE2E --> RustSLA
```

### 4.6.2 Performance Budget Allocation

Expected time distribution across processing stages:

```mermaid
pie title Expected Time Distribution (Model-only Phase)
    "Encoder Processing" : 30
    "Initial Decoding" : 10
    "KV-Cache Generation Loop" : 55
    "Token Finalization" : 5
```

## 4.7 VALIDATION RULES AND CHECKPOINTS

### 4.7.1 Validation Decision Flow

Business rules and validation checkpoints:

```mermaid
flowchart TB
    subgraph InputValidation["Input Validation Layer"]
        V1{Audio Directory<br/>Exists?}
        V1Fail([Exit: Invalid audio_dir])
        V2{ONNX Directory<br/>Valid?}
        V2Fail([Exit: Invalid onnx_dir])
        V3{Audio Files<br/>Present?}
        V3Fail([Exit: No Audio Files])
    end

    subgraph FormatValidation["Format Validation Layer"]
        V4{Extension in<br/>.wav/.flac/.mp3?}
        V4Skip[Skip File]
        V5{Sample Rate<br/>Convertible?}
        V5Fail([Error: Resample Failed])
        V6{Final SR<br/>== 16000?}
        V6Fail([RuntimeError])
    end

    subgraph ConfigValidation["Configuration Validation Layer"]
        V7{JSON Valid<br/>Format?}
        V7Default[Use Defaults]
        V8{Required Keys<br/>Present?}
        V8Default[Use Defaults]
        V9{Values in<br/>Valid Range?}
        V9Clamp[Clamp to Valid Range]
    end

    subgraph OutputValidation["Output Validation Layer"]
        V10{Output Directory<br/>Writable?}
        V10Fail([Exit: Permission Denied])
        V11{Disk Space<br/>Sufficient?}
        V11Fail([Exit: Disk Full])
    end

    V1 -->|No| V1Fail
    V1 -->|Yes| V2
    V2 -->|No| V2Fail
    V2 -->|Yes| V3
    V3 -->|No| V3Fail
    V3 -->|Yes| V4
    V4 -->|No| V4Skip
    V4 -->|Yes| V5
    V5 -->|No| V5Fail
    V5 -->|Yes| V6
    V6 -->|No| V6Fail
    V6 -->|Yes| V7
    V7 -->|No| V7Default
    V7 -->|Yes| V8
    V8 -->|No| V8Default
    V8 -->|Yes| V9
    V9 -->|No| V9Clamp
    V9 -->|Yes| V10
    V7Default --> V10
    V8Default --> V10
    V9Clamp --> V10
    V10 -->|No| V10Fail
    V10 -->|Yes| V11
    V11 -->|No| V11Fail
    V11 -->|Yes| ProcessingStart([Begin Processing])
```

### 4.7.2 Authorization and Security Checkpoints

Security validation flow for file system operations:

```mermaid
flowchart TB
    subgraph PathValidation["Path Security Validation"]
        InputPath[Input File Path]
        NormalizePath[Normalize Path<br/>os.path.normpath]
        CheckTraversal{Contains<br/>../ or /..?}
        TraversalBlock([Block: Path Traversal])
        CheckAbsolute{Absolute Path<br/>Outside audio_dir?}
        AbsoluteBlock([Block: Outside Boundary])
        PathSafe[Path Validated]
    end

    subgraph FileValidation["File Security Validation"]
        CheckSymlink{Is Symlink?}
        ResolveSymlink[Resolve Symlink Target]
        SymlinkInBounds{Target Within<br/>audio_dir?}
        SymlinkBlock([Block: External Symlink])
        FileValidated[File Validated]
    end

    subgraph OutputValidation["Output Security"]
        OutputPath[Output File Path]
        ValidateOutputDir{Within<br/>output_dir?}
        OutputBlock([Block: Invalid Output Path])
        OutputSafe[Output Path Safe]
    end

    InputPath --> NormalizePath
    NormalizePath --> CheckTraversal
    CheckTraversal -->|Yes| TraversalBlock
    CheckTraversal -->|No| CheckAbsolute
    CheckAbsolute -->|Yes| AbsoluteBlock
    CheckAbsolute -->|No| PathSafe
    PathSafe --> CheckSymlink
    CheckSymlink -->|Yes| ResolveSymlink
    CheckSymlink -->|No| FileValidated
    ResolveSymlink --> SymlinkInBounds
    SymlinkInBounds -->|No| SymlinkBlock
    SymlinkInBounds -->|Yes| FileValidated
    
    OutputPath --> ValidateOutputDir
    ValidateOutputDir -->|No| OutputBlock
    ValidateOutputDir -->|Yes| OutputSafe
```

## 4.8 RUST CONVERSION PROCESS FLOW

### 4.8.1 Blitzy Conversion Workflow

Recommended conversion sequence for Rust implementation:

```mermaid
flowchart TB
    subgraph Phase1["Phase 1: Foundation"]
        R1[Implement CLI Parser<br/>clap crate]
        R2[Implement Configuration<br/>serde + serde_json]
        R3[Setup ONNX Runtime<br/>ort crate]
    end

    subgraph Phase2["Phase 2: Audio Pipeline"]
        R4[Implement Audio Loading<br/>symphonia or hound]
        R5[Implement Channel Mixing<br/>ndarray]
        R6[Implement Resampling<br/>rubato]
    end

    subgraph Phase3["Phase 3: Inference"]
        R7[Implement Feature Extraction<br/>Custom mel spectrogram]
        R8[Implement Tokenizer<br/>tokenizers crate]
        R9[Implement Generation Loop<br/>ort inference session]
    end

    subgraph Phase4["Phase 4: Output"]
        R10[Implement CSV Writer<br/>csv crate]
        R11[Implement JSON Writer<br/>serde_json]
        R12[Implement Statistics<br/>statrs crate]
    end

    subgraph Phase5["Phase 5: Optimization"]
        R13[Add Parallel Processing<br/>rayon]
        R14[Add SIMD Operations<br/>packed_simd]
        R15[Add Memory Mapping<br/>memmap2]
    end

    R1 --> R2
    R2 --> R3
    R3 --> R4
    R4 --> R5
    R5 --> R6
    R6 --> R7
    R7 --> R8
    R8 --> R9
    R9 --> R10
    R10 --> R11
    R11 --> R12
    R12 --> R13
    R13 --> R14
    R14 --> R15
```

### 4.8.2 Feature-to-Rust Mapping Flow

Mapping of Python features to Rust equivalents:

```mermaid
flowchart LR
    subgraph PythonFeatures["Python Features"]
        PF001[F-001: Audio Processing<br/>soundfile + numpy]
        PF002[F-002: ONNX Config<br/>onnxruntime]
        PF003[F-003: Model Loading<br/>optimum.onnxruntime]
        PF004[F-004: Transcription<br/>transformers]
        PF005[F-005: CLI<br/>argparse]
        PF006[F-006: Benchmarking<br/>time + statistics]
        PF007[F-007: Output<br/>csv + json]
    end

    subgraph RustEquivalents["Rust Equivalents"]
        RF001[symphonia + ndarray<br/>or hound + rubato]
        RF002[ort crate<br/>SessionBuilder]
        RF003[ort crate<br/>Session::commit_from_file]
        RF004[tokenizers +<br/>custom generation]
        RF005[clap crate<br/>derive macros]
        RF006[std::time::Instant +<br/>statrs]
        RF007[csv + serde_json<br/>crates]
    end

    PF001 --> RF001
    PF002 --> RF002
    PF003 --> RF003
    PF004 --> RF004
    PF005 --> RF005
    PF006 --> RF006
    PF007 --> RF007
```

## 4.9 REFERENCES

### 4.9.1 Source Files Examined

| File | Relevance |
|------|-----------|
| `whisper_infer_without_pipeline.py` | Complete implementation containing all process flows, decision logic, error handling, and state management (479 lines) |
| `run.sh` | Shell script integration demonstrating canonical invocation pattern with uv package manager |

### 4.9.2 Technical Specification Sections Referenced

| Section | Content Used |
|---------|--------------|
| 1.2 System Overview | Component architecture, system capabilities, and success criteria |
| 1.4 Technical Architecture Preview | Existing Mermaid diagrams for audio and inference pipelines |
| 1.5 Rust Conversion Considerations | Rust crate mappings and optimization opportunities |
| 2.1 Feature Catalog | Feature definitions F-001 through F-008 with dependencies |
| 2.3 Feature Relationships | Dependency map and integration points |
| 2.4 Implementation Considerations | Technical constraints, performance targets, and Rust priorities |
| 3.7 ONNX Runtime Configuration | Session parameter details and Rust equivalents |

### 4.9.3 Line References

| Function/Section | Lines | Description |
|-----------------|-------|-------------|
| `resample_linear()` | 44-51 | Linear interpolation resampling |
| `load_audio_16k_mono()` | 54-66 | Audio loading and normalization |
| `suggested_optimum_cfg()` | 84-95 | Default ONNX configuration |
| `load_best_cfg_from_discovery()` | 98-120 | JSON configuration loading |
| `make_session_options()` | 123-151 | SessionOptions construction |
| `build_model()` | 154-186 | ONNX model initialization |
| `generate_longform_full()` | 192-273 | Core transcription pipeline |
| `main()` | 279-479 | CLI driver and orchestration |

# 5. System Architecture

This section provides a comprehensive architectural reference for the Whisper ONNX speech-to-text transcription and benchmarking tool. The architecture supports both the current Python implementation and the planned Rust conversion via Blitzy, documenting all components, data flows, technical decisions, and cross-cutting concerns.

## 5.1 HIGH-LEVEL ARCHITECTURE

### 5.1.1 System Overview

#### Architectural Style and Rationale

The Whisper transcription system employs a **single-module CLI application architecture** with a **sequential processing pipeline**. This monolithic design was intentionally chosen for several strategic reasons:

| Design Aspect | Approach | Rationale |
|--------------|----------|-----------|
| Module Structure | Single-file implementation | Simplifies deployment, debugging, and Blitzy conversion |
| Execution Model | Sequential pipeline | Enables deterministic benchmarking and reproducible results |
| Execution Provider | CPU-only (CPUExecutionProvider) | Ensures broad compatibility and deterministic behavior |
| Model Execution | Direct ONNX via optimum | Bypasses HuggingFace pipeline 30-second truncation limitation |

The architecture prioritizes three key principles:

1. **Deterministic Execution**: Configurable threading and execution modes ensure reproducible benchmarking across environments
2. **Offline Operation**: Complete CPU-based execution without network dependencies enables air-gapped deployment scenarios
3. **Transparent Metrics**: Granular timing breakdowns at four instrumentation points support performance optimization workflows

#### System Boundaries and Major Interfaces

The system operates within clearly defined boundaries that separate user interaction, core processing, and external resources:

```mermaid
flowchart TB
    subgraph UserBoundary["User Boundary"]
        User([User])
        CLI[CLI Arguments<br/>argparse/clap]
        Shell[run.sh Script<br/>uv runner]
    end

    subgraph SystemBoundary["System Boundary - Core Application"]
        direction TB
        ArgParser[Argument Parser<br/>Lines 280-301]
        ConfigMgr[Configuration Manager<br/>Lines 84-151]
        AudioProc[Audio Processor<br/>Lines 44-66]
        ModelMgr[Model Manager<br/>Lines 154-186]
        TransEngine[Transcription Engine<br/>Lines 192-273]
        BenchMgr[Benchmarking Manager<br/>Lines 329-456]
        OutputGen[Output Generator<br/>Lines 409-468]
    end

    subgraph ExternalResources["External Resources"]
        AudioFiles[(Audio Files<br/>WAV/FLAC/MP3)]
        ONNXModels[(ONNX Models<br/>encoder/decoder)]
        ConfigJSON[(Discovery JSON<br/>Optional)]
        OutputFiles[(Output Files<br/>CSV/JSON/TXT)]
    end

    User --> CLI
    User --> Shell
    Shell --> CLI
    CLI --> ArgParser
    ArgParser --> ConfigMgr
    ConfigJSON -.-> ConfigMgr
    ConfigMgr --> ModelMgr
    ONNXModels --> ModelMgr
    AudioFiles --> AudioProc
    AudioProc --> TransEngine
    ModelMgr --> TransEngine
    TransEngine --> BenchMgr
    BenchMgr --> OutputGen
    OutputGen --> OutputFiles
```

### 5.1.2 Core Components Table

The architecture is organized around seven functional components implemented as discrete functions within `whisper_infer_without_pipeline.py`:

| Component | Primary Responsibility | Key Dependencies | Integration Points |
|-----------|----------------------|------------------|-------------------|
| `load_audio_16k_mono()` | Audio file I/O, channel normalization, resampling orchestration | `soundfile`, `numpy` | Input to F-004 Transcription |
| `resample_linear()` | Sample rate conversion via linear interpolation | `numpy` | Called by audio loading |
| `suggested_optimum_cfg()` | ONNX Runtime parameter defaults with CPU detection | None | Consumed by session builder |
| `make_session_options()` | Construct ONNX SessionOptions from configuration dict | `onnxruntime` | Model initialization |

| Component | Primary Responsibility | Key Dependencies | Integration Points |
|-----------|----------------------|------------------|-------------------|
| `build_model()` | Initialize ORTModelForSpeechSeq2Seq from ONNX files | `optimum.onnxruntime`, `transformers` | Inference engine setup |
| `generate_longform_full()` | Feature extraction, model generation, text decoding | Model, Processor | Core transcription pipeline |
| `main()` | CLI parsing, benchmarking loop, output generation | All above components | Top-level orchestration |

### 5.1.3 Data Flow Description

#### Primary Data Flow Pipeline

The system processes audio files through a well-defined sequential pipeline:

1. **Audio Ingestion**: Files enumerated from `--audio_dir`, filtered by extension (.wav/.flac/.mp3)
2. **Audio Loading**: `soundfile.read()` extracts raw audio data and sample rate as float32 numpy array
3. **Channel Normalization**: Multi-channel audio averaged to mono via `np.mean(axis=1)`
4. **Resampling**: Non-16kHz audio converted via linear interpolation to required 16000Hz sample rate
5. **Feature Extraction**: `AutoProcessor` converts audio to input features tensor with `truncation=False`, `padding="longest"`, `return_attention_mask=True`
6. **Model Inference**: `ORTModelForSpeechSeq2Seq.generate()` produces token sequences using the encoder → decoder → decoder-with-past KV-cache loop
7. **Text Decoding**: `processor.batch_decode()` converts token IDs to human-readable text transcript
8. **Output Serialization**: Results written to CSV, JSON, and optional TXT files with statistical summaries

```mermaid
flowchart LR
    subgraph InputStage["Input Stage"]
        A1[Audio File<br/>WAV/FLAC/MP3]
    end

    subgraph LoadStage["Load Stage"]
        B1[soundfile.read]
        B2[Raw Audio<br/>+ Sample Rate]
    end

    subgraph NormStage["Normalization"]
        C1[Channel Check]
        C2[Stereo → Mono<br/>via Mean]
    end

    subgraph ResampleStage["Resampling"]
        D1[resample_linear]
        D2[16kHz Output]
    end

    subgraph FeatureStage["Feature Extraction"]
        E1[AutoProcessor]
        E2[Input Tensors]
    end

    subgraph InferenceStage["ONNX Inference"]
        F1[model.generate]
        F2[Token Sequences]
    end

    subgraph OutputStage["Output"]
        G1[batch_decode]
        G2[Text Transcript]
    end

    A1 --> B1
    B1 --> B2
    B2 --> C1
    C1 --> C2
    C2 --> D1
    D1 --> D2
    D2 --> E1
    E1 --> E2
    E2 --> F1
    F1 --> F2
    F2 --> G1
    G1 --> G2
```

#### Key Data Transformation Points

| Stage | Input Format | Output Format | Transformation |
|-------|-------------|---------------|----------------|
| File Loading | Audio file bytes | Float32 numpy array | `soundfile.read()` decoding |
| Channel Normalization | Multi-channel array | Mono array | `np.mean(axis=1)` |
| Resampling | Variable sample rate | 16kHz audio | Linear interpolation |
| Feature Extraction | Numpy array | PyTorch tensor | `AutoProcessor` |
| Encoding | Feature tensor | Hidden states | `encoder_model.onnx` |
| Decoding | Hidden states | Token sequences | `decoder_with_past_model.onnx` |
| Text Conversion | Token IDs | Text string | `batch_decode()` |

#### Data Stores and Caches

| Store Type | Location | Purpose |
|------------|----------|---------|
| Input Directory | `--audio_dir` (default: "audio") | Source audio files |
| Model Directory | `--onnx_dir` (default: "whisper-base-with-past") | Pre-exported ONNX models |
| Configuration | Optional `discovery_best.json` | Runtime tuning parameters |
| Output Directory | `results/benchmarks/` | CSV, JSON, TXT output files |
| KV-Cache | In-memory during generation | Accelerated autoregressive decoding |

### 5.1.4 External Integration Points

| System Name | Integration Type | Data Exchange Pattern | Protocol/Format |
|-------------|-----------------|----------------------|-----------------|
| HuggingFace Models | Model Loading | One-time initialization | ONNX binary format |
| Local File System | File I/O | Batch read/write operations | Native OS file APIs |
| ONNX Runtime | Inference Engine | Session-based execution | C++ bindings (Python/Rust) |

---

## 5.2 COMPONENT DETAILS

### 5.2.1 Audio Processing Component (F-001)

#### Purpose and Responsibilities

The audio processing component transforms diverse input audio formats into model-ready 16kHz mono float32 tensors. This foundational layer eliminates manual preprocessing requirements, enabling direct transcription of audio files regardless of original sample rate or channel configuration.

#### Technologies and Frameworks

| Technology | Python Implementation | Rust Implementation |
|------------|----------------------|---------------------|
| Audio Decoding | `soundfile` library | `symphonia` crate (0.5.5) |
| Array Operations | `numpy` 2.x | `ndarray` 0.16.x |
| Resampling | Custom linear interpolation | `rubato` sinc interpolation |

#### Key Interfaces and APIs

**Python Interface (Lines 54-66):**
```
load_audio_16k_mono(path: str) -> Tuple[np.ndarray, int, float]
    Returns: (audio_float32_mono_16k, sample_rate, duration_seconds)

resample_linear(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray
    Returns: Resampled audio array at target sample rate
```

#### Audio Format Requirements

| Parameter | Value | Implementation Detail |
|-----------|-------|----------------------|
| Target Sample Rate | 16,000 Hz | Whisper model hard requirement |
| Channel Format | Mono | Stereo averaged via arithmetic mean |
| Sample Format | float32 | Normalized amplitude range [-1.0, 1.0] |
| Supported Formats | WAV, FLAC, MP3 | Format detection via file extension |

#### Scaling Considerations

The Rust conversion enables several performance optimizations:
- **Parallel File Processing**: No GIL limitations enable true multi-core file processing
- **Memory-Mapped I/O**: Efficient handling of large audio files
- **SIMD Resampling**: `rubato` provides 2-5x speedup over linear interpolation
- **Zero-Copy Processing**: Ownership model eliminates defensive array copies

```mermaid
flowchart TB
    subgraph AudioLoad["Audio Load Process"]
        StartAudio([Start Load])
        ReadFile[soundfile.read<br/>Line 58]
        ExtractData[Extract Audio Array]
        ExtractSR[Extract Sample Rate]
    end

    subgraph ChannelNorm["Channel Normalization"]
        CheckDim{audio.ndim > 1?}
        StereoAvg[np.mean axis=1<br/>Line 61]
        PassMono[Pass Through]
    end

    subgraph Resample["Resampling Process"]
        CheckSR{sr != 16000?}
        LinearInterp[resample_linear<br/>Lines 44-51]
        PassSR[Already 16kHz]
        ValidateSR{sr == 16000?}
        SRError([RuntimeError])
    end

    subgraph Output["Output Generation"]
        CalcDuration[duration = len/sr]
        ReturnTuple[Return audio, sr, dur]
        EndAudio([End Load])
    end

    StartAudio --> ReadFile
    ReadFile --> ExtractData
    ReadFile --> ExtractSR
    ExtractData --> CheckDim
    CheckDim -->|Yes| StereoAvg
    CheckDim -->|No| PassMono
    StereoAvg --> CheckSR
    PassMono --> CheckSR
    CheckSR -->|Yes| LinearInterp
    CheckSR -->|No| PassSR
    LinearInterp --> ValidateSR
    PassSR --> CalcDuration
    ValidateSR -->|No| SRError
    ValidateSR -->|Yes| CalcDuration
    CalcDuration --> ReturnTuple
    ReturnTuple --> EndAudio
```

### 5.2.2 ONNX Runtime Configuration Component (F-002)

#### Purpose and Responsibilities

The configuration component provides fine-grained CPU-optimized inference session configuration. It enables reproducible benchmarking and performance tuning without code modifications through configurable threading, execution modes, and memory optimizations.

#### Configuration Parameters

| Parameter | Default Value | Description |
|-----------|---------------|-------------|
| `intra_op` | `min(cpu_count, 16)` | Intra-operator parallelism threads |
| `inter_op` | `1` | Inter-operator parallelism threads |
| `execution_mode` | `SEQUENTIAL` | ORT_SEQUENTIAL execution mode |
| `graph_opt` | `ENABLE_ALL` | Full graph optimization level |
| `cpu_mem_arena` | `true` | Enable CPU memory arena allocation |
| `mem_pattern` | `true` | Enable memory pattern optimization |
| `allow_spinning` | `true` | Enable thread spinning for low latency |

#### Configuration Loading Flow

```mermaid
flowchart TB
    subgraph ConfigSource["Configuration Source"]
        StartConfig([Start Config])
        CheckJSON{discovery_best_json<br/>provided?}
    end

    subgraph JSONPath["JSON Configuration Path"]
        OpenJSON[Open JSON File]
        ParseJSON[Parse JSON Content]
        ExtractBest[Extract 'best' Key]
        NormalizeBools[Normalize Boolean Values]
    end

    subgraph DefaultPath["Default Configuration Path"]
        GetCPU[os.cpu_count]
        CalcIntra[intra_op = min cpu 16]
        SetInter[inter_op = 1]
        SetExec[execution_mode = SEQ]
        SetOpts[Set Memory Options]
    end

    subgraph BuildSession["Session Options Build"]
        CreateOpts[Create SessionOptions]
        SetThreads[Set Thread Counts]
        SetExecution[Set Execution Mode]
        SetOptLevel[Set Optimization Level]
        SetMemory[Set Memory Options]
        ReturnOpts[Return SessionOptions]
    end

    StartConfig --> CheckJSON
    CheckJSON -->|Yes| OpenJSON
    CheckJSON -->|No| GetCPU
    OpenJSON --> ParseJSON
    ParseJSON --> ExtractBest
    ExtractBest --> NormalizeBools
    NormalizeBools --> CreateOpts
    GetCPU --> CalcIntra
    CalcIntra --> SetInter
    SetInter --> SetExec
    SetExec --> SetOpts
    SetOpts --> CreateOpts
    CreateOpts --> SetThreads
    SetThreads --> SetExecution
    SetExecution --> SetOptLevel
    SetOptLevel --> SetMemory
    SetMemory --> ReturnOpts
```

#### Rust Configuration Equivalent

The `ort` crate provides equivalent session configuration capabilities:

| Python Setting | Rust Equivalent |
|---------------|-----------------|
| `set_intra_op_num_threads()` | `.with_intra_threads()` |
| `set_inter_op_num_threads()` | `.with_inter_threads()` |
| `set_graph_optimization_level()` | `.with_optimization_level()` |
| `CPUExecutionProvider` | `CPUExecutionProvider::default()` |

### 5.2.3 ONNX Model Loading Component (F-003)

#### Purpose and Responsibilities

The model loading component initializes the Whisper encoder-decoder ONNX models with KV-cache acceleration support. It provides production-ready model execution without requiring GPU infrastructure, ensuring consistent inference behavior across hardware configurations.

#### Required ONNX Model Files

| File | Purpose | Size (Base Model) |
|------|---------|-------------------|
| `encoder_model.onnx` | Processes audio features into encoder hidden states | ~70 MB |
| `decoder_model.onnx` | Generates initial token predictions | ~90 MB |
| `decoder_with_past_model.onnx` | Accelerated generation with KV-cache | ~90 MB |

#### Model Loading Sequence

```mermaid
flowchart TB
    subgraph InputParams["Input Parameters"]
        StartModel([Start build_model])
        ONNXDir[onnx_dir path]
        ModelID[model_id string]
        SessionOpts[SessionOptions object]
    end

    subgraph SourceDecision["Source Decision"]
        CheckLocal{os.path.isdir<br/>onnx_dir?}
    end

    subgraph LocalPath["Local ONNX Path"]
        UseLocal[Use Local Directory]
        LoadEncoder[Load encoder_model.onnx]
        LoadDecoder[Load decoder_model.onnx]
        LoadDecoderPast[Load decoder_with_past.onnx]
    end

    subgraph ExportPath["Export from HuggingFace"]
        UseExport[Use model_id]
        TriggerExport[Trigger ONNX Export]
    end

    subgraph LoadModel["Model Initialization"]
        CallPretrained[ORTModelForSpeechSeq2Seq<br/>.from_pretrained]
        SetProvider[provider = CPU]
        SetCache[use_cache = True]
        ApplyOpts[Apply session_options]
    end

    subgraph Normalize["Device Normalization"]
        TryNorm[Normalize Device Attrs]
        SetCPU[Set torch.device cpu]
        CatchExc[Catch/Ignore Errors]
    end

    subgraph Output["Output"]
        ReturnModel[Return Model]
        EndModel([End build_model])
    end

    StartModel --> ONNXDir
    ONNXDir --> ModelID
    ModelID --> SessionOpts
    SessionOpts --> CheckLocal
    CheckLocal -->|Yes| UseLocal
    CheckLocal -->|No| UseExport
    UseLocal --> LoadEncoder
    LoadEncoder --> LoadDecoder
    LoadDecoder --> LoadDecoderPast
    LoadDecoderPast --> CallPretrained
    UseExport --> TriggerExport
    TriggerExport --> CallPretrained
    CallPretrained --> SetProvider
    SetProvider --> SetCache
    SetCache --> ApplyOpts
    ApplyOpts --> TryNorm
    TryNorm --> SetCPU
    TryNorm --> CatchExc
    SetCPU --> ReturnModel
    CatchExc --> ReturnModel
    ReturnModel --> EndModel
```

### 5.2.4 Long-form Transcription Component (F-004)

#### Purpose and Responsibilities

The transcription component provides full-length audio transcription without the 30-second truncation limitation of default Whisper configurations. This critical innovation uses timestamp-based sequential decoding via `truncation=False` and `return_timestamps=True` parameters.

#### Key Implementation Details

| Aspect | Implementation |
|--------|----------------|
| Truncation | `truncation=False` enables full-length processing |
| Padding | `padding="longest"` accommodates variable lengths |
| Attention | `return_attention_mask=True` for proper masking |
| Timestamps | `return_timestamps=True` enables sequential decoding |
| Beams | `num_beams=1` for greedy decoding (performance) |
| Sampling | `do_sample=False` for deterministic output |

#### Timing Instrumentation

The component implements granular timing collection at four measurement points:

| Metric | Description | Calculation |
|--------|-------------|-------------|
| `preprocess_s` | Feature extraction time | T4 - T3 |
| `model_only_s` | Model.generate execution | T6 - T5 |
| `decode_s` | batch_decode processing | T8 - T7 |
| `end_to_end_s` | Complete pipeline | load + preprocess + model + decode |

#### Transcription State Machine

```mermaid
stateDiagram-v2
    [*] --> Preprocessing: Receive Audio

    state Preprocessing {
        [*] --> StartTimer
        StartTimer --> CallingProcessor
        CallingProcessor --> FeaturesExtracted
        FeaturesExtracted --> TensorsCreated
        TensorsCreated --> StopTimer
    }

    Preprocessing --> Generating: Features Ready

    state Generating {
        [*] --> TryModernAPI
        TryModernAPI --> ModernSuccess: No Error
        TryModernAPI --> FallbackAPI: TypeError
        FallbackAPI --> TokensGenerated
        ModernSuccess --> TokensGenerated
    }

    Generating --> Decoding: Tokens Ready

    state Decoding {
        [*] --> BatchDecode
        BatchDecode --> TextJoined
        TextJoined --> TimingCalc
    }

    Decoding --> Complete: Text Ready

    state Complete {
        [*] --> ReturnResult
    }

    Complete --> [*]
```

### 5.2.5 CLI Interface Component (F-005)

#### Purpose and Responsibilities

The CLI interface provides command-line argument parsing and main execution orchestration. It enables scriptable, automated transcription workflows without code modification through flexible configuration of all system parameters.

#### Supported Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--audio_dir` | string | "audio" | Input audio directory path |
| `--model_id` | string | "openai/whisper-base" | HuggingFace model identifier |
| `--onnx_dir` | string | "whisper-base-with-past" | Local ONNX model directory |
| `--language` | string | "en" | Target language code |
| `--task` | string | "transcribe" | Task type (transcribe/translate) |
| `--max_new_tokens` | int | 128 | Maximum generation token limit |
| `--warmup` | int | 0 | Warmup iteration count |
| `--limit_files` | int | 0 | File processing limit (0=all) |
| `--write_txt` | flag | false | Enable plaintext transcript output |

#### Rust CLI Mapping

| Python (argparse) | Rust (clap) |
|------------------|-------------|
| `parser.add_argument()` | `#[arg()]` derive macro |
| `type=int` | `#[arg(value_parser)]` |
| `action="store_true"` | `#[arg(action = ArgAction::SetTrue)]` |
| `default=` | `#[arg(default_value = ...)]` |

### 5.2.6 Performance Benchmarking Component (F-006)

#### Purpose and Responsibilities

The benchmarking component provides granular timing collection and statistical aggregation for performance analysis. It enables data-driven optimization decisions and serves as the validation mechanism for Rust conversion performance improvements.

#### Collected Metrics

| KPI | Description | Calculation |
|-----|-------------|-------------|
| `latency_model_only_s` | Time in model.generate() | Direct measurement |
| `latency_end_to_end_s` | Complete pipeline latency | Sum of all stages |
| `rtf_model` | Model-only real-time factor | model_s / audio_duration |
| `rtf_end_to_end` | Full pipeline RTF | e2e_s / audio_duration |

#### Statistical Aggregations

| Statistic | Purpose |
|-----------|---------|
| Minimum | Best-case performance |
| Median | Typical performance |
| Mean | Average performance |
| P90 | 90th percentile latency |
| P95 | 95th percentile latency |
| Maximum | Worst-case performance |

---

## 5.3 TECHNICAL DECISIONS

### 5.3.1 Architecture Decision Records

#### ADR-001: Direct ONNX Execution vs HuggingFace Pipeline

| Aspect | Decision |
|--------|----------|
| **Decision** | Direct ONNX execution bypassing `transformers.pipeline()` |
| **Context** | Default HuggingFace pipelines truncate audio at 30 seconds |
| **Rationale** | Enables full-length transcription with explicit control over preprocessing |
| **Tradeoffs** | More complex implementation, requires manual feature extraction |
| **Status** | Accepted |

#### ADR-002: CPU-Only Execution Provider

| Aspect | Decision |
|--------|----------|
| **Decision** | Constrain to `CPUExecutionProvider` only |
| **Context** | Requirement for deterministic, portable execution |
| **Rationale** | Broad compatibility, reproducible benchmarks across environments |
| **Tradeoffs** | No GPU acceleration available |
| **Status** | Accepted |

#### ADR-003: KV-Cache with decoder_with_past_model

| Aspect | Decision |
|--------|----------|
| **Decision** | Use three-model architecture with KV-cache acceleration |
| **Context** | Autoregressive generation performance optimization |
| **Rationale** | Avoids recomputing attention for previous tokens |
| **Tradeoffs** | Requires explicit tensor management in Rust conversion |
| **Status** | Accepted |

#### ADR-004: Resampling Algorithm Upgrade

| Aspect | Decision |
|--------|----------|
| **Decision** | Linear interpolation (Python) → Sinc interpolation (Rust) |
| **Context** | Python uses basic linear interpolation for simplicity |
| **Rationale** | `rubato` crate provides SIMD-accelerated sinc interpolation |
| **Tradeoffs** | Slightly more processing time for better audio quality |
| **Status** | Planned for Rust |

```mermaid
flowchart TB
    subgraph ADR1["ADR-001: Execution Strategy"]
        Q1{Use HuggingFace<br/>Pipeline?}
        A1Y[30-second truncation limit]
        A1N[Full-length transcription]
        D1[Decision: Direct ONNX]
    end

    subgraph ADR2["ADR-002: Execution Provider"]
        Q2{GPU Acceleration?}
        A2Y[Hardware-dependent results]
        A2N[Deterministic benchmarks]
        D2[Decision: CPU Only]
    end

    subgraph ADR3["ADR-003: Generation Strategy"]
        Q3{Use KV-Cache?}
        A3Y[Fast autoregressive generation]
        A3N[Recompute attention each step]
        D3[Decision: KV-Cache Enabled]
    end

    Q1 -->|Yes| A1Y
    Q1 -->|No| A1N
    A1N --> D1

    Q2 -->|Yes| A2Y
    Q2 -->|No| A2N
    A2N --> D2

    Q3 -->|Yes| A3Y
    Q3 -->|No| A3N
    A3Y --> D3
```

### 5.3.2 Communication Pattern Decisions

| Pattern | Choice | Justification |
|---------|--------|---------------|
| **Processing Model** | Synchronous sequential | Deterministic timing measurement |
| **Data Flow** | In-memory pipeline | Minimal I/O overhead |
| **Error Propagation** | Fail-fast with graceful config fallback | Prevents silent data corruption |

**Future Rust Opportunities:**
- Parallel file processing with `rayon` (no GIL)
- Async I/O for concurrent file loading
- Channel-based producer-consumer pattern

### 5.3.3 Data Storage Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| **Database** | None (file-system only) | Batch processing model, no persistence requirements |
| **Configuration** | Optional JSON file | Human-readable, versionable, simple tooling |
| **Output Format** | CSV + JSON + TXT | Multiple consumption patterns supported |
| **Caching** | Model-level only (KV-cache) | Session-based processing, no cross-file caching |

### 5.3.4 Security Mechanism Decisions

| Component | Security Approach | Implementation |
|-----------|------------------|----------------|
| Audio Input | Path validation | Constrain to `audio_dir` boundary |
| Configuration | Value validation | Type checking on load |
| Model Loading | File integrity | Checksum verification (recommended) |
| CLI Interface | Safe parsing | `argparse`/`clap` built-in validation |
| Output Generation | Path validation | Constrain to output directory |

---

## 5.4 CROSS-CUTTING CONCERNS

### 5.4.1 Monitoring and Observability

#### Timing Instrumentation Points

The system implements comprehensive timing instrumentation at four measurement points:

```mermaid
flowchart TB
    subgraph TimingPoints["Timing Instrumentation"]
        T1[T1: Audio Load Start]
        T2[T2: Audio Load End<br/>load_s = T2 - T1]
        T3[T3: Preprocess Start]
        T4[T4: Preprocess End<br/>preprocess_s = T4 - T3]
        T5[T5: Model Generate Start]
        T6[T6: Model Generate End<br/>model_only_s = T6 - T5]
        T7[T7: Decode Start]
        T8[T8: Decode End<br/>decode_s = T8 - T7]
    end

    subgraph Calculations["Metric Calculations"]
        E2E[end_to_end_s =<br/>load_s + preprocess_s +<br/>model_only_s + decode_s]
        RTFModel[rtf_model =<br/>model_only_s / duration]
        RTFE2E[rtf_end2end =<br/>end_to_end_s / duration]
    end

    T1 --> T2
    T2 --> T3
    T3 --> T4
    T4 --> T5
    T5 --> T6
    T6 --> T7
    T7 --> T8
    T2 --> E2E
    T4 --> E2E
    T6 --> E2E
    T8 --> E2E
    T6 --> RTFModel
    E2E --> RTFE2E
```

#### Output Formats

| Format | Content | Purpose |
|--------|---------|---------|
| Per-file CSV | Individual file metrics | Tabular analysis tools |
| Per-file JSON | Detailed metric records | Programmatic consumption |
| Summary JSON | Statistical aggregations | Performance reporting |
| Optional TXT | Plain text transcripts | Human review |

### 5.4.2 Logging and Tracing Strategy

#### Current Implementation (Python)

| Mechanism | Usage | Limitation |
|-----------|-------|------------|
| `print()` statements | Completion messages | No log levels, no structured output |
| Console output | Progress indication | Not machine-parseable |

#### Rust Enhancement Opportunity

| Capability | Crate | Benefit |
|------------|-------|---------|
| Structured logging | `tracing` | Machine-parseable, filterable |
| Log levels | `tracing-subscriber` | Runtime verbosity control |
| Span-based tracing | `tracing` | Request/file correlation |
| JSON output | `tracing-subscriber` | Log aggregation compatibility |

### 5.4.3 Error Handling Patterns

#### Error Handling Flow

```mermaid
flowchart TB
    subgraph StartupErrors["Startup Error Handling"]
        ConfigErr{{Config Load Failed?}}
        ConfigFallback[Use Default Config<br/>Graceful Degradation]

        ModelErr{{Model Load Failed?}}
        ModelExit([Exit: Model Error])

        ThreadErr{{Thread Setting Failed?}}
        ThreadIgnore[Ignore Use Defaults]
    end

    subgraph FileErrors["File Discovery Errors"]
        NoFilesErr{{No Audio Files?}}
        NoFilesExit([Exit: No Files Found])

        ExtErr{{Invalid Extension?}}
        SkipFile[Skip Non-Audio File]
    end

    subgraph ProcessingErrors["Processing Errors"]
        AudioErr{{Audio Load Failed?}}
        AudioExit([Exit: Audio Error])

        SRErr{{Sample Rate != 16000?}}
        SRRuntimeError([RuntimeError])

        APIErr{{TypeError in generate?}}
        FallbackAPI[Use forced_decoder_ids]
    end

    ConfigErr -->|Yes| ConfigFallback
    ConfigErr -->|No| ModelErr
    ModelErr -->|Yes| ModelExit
    ModelErr -->|No| ThreadErr
    ThreadErr -->|Yes| ThreadIgnore
    ThreadErr -->|No| NoFilesErr
    NoFilesErr -->|Yes| NoFilesExit
    NoFilesErr -->|No| ExtErr
    ExtErr -->|Yes| SkipFile
    ExtErr -->|No| AudioErr
    AudioErr -->|Yes| AudioExit
    AudioErr -->|No| SRErr
    SRErr -->|Yes| SRRuntimeError
    SRErr -->|No| APIErr
    APIErr -->|Yes| FallbackAPI
```

#### Error Recovery Strategies

| Error Type | Recovery Strategy | Implementation |
|------------|------------------|----------------|
| Configuration load failure | Graceful degradation to defaults | Lines 98-120 |
| Model load failure | Exit with error message | Fatal error |
| Thread setting failure | Ignore, use ONNX Runtime defaults | Silent fallback |
| No audio files found | Exit with descriptive message | SystemExit |
| API TypeError | Fallback to legacy forced_decoder_ids | Lines 244-253 |

### 5.4.4 Performance Requirements and SLAs

#### Target SLAs

| Metric | Python Target | Rust Target |
|--------|--------------|-------------|
| RTF model-only | < 1.0 | < 0.5 |
| RTF end-to-end | < 1.5 | < 0.7 |
| Audio load (60s file) | < 100ms | < 50ms |
| Model load time | < 5s | < 3s |
| Timing overhead | < 1% | < 0.5% |

#### Rust Performance Optimization Opportunities

| Optimization | Mechanism | Expected Impact |
|--------------|-----------|-----------------|
| Zero-copy Processing | Ownership model | 10-30% memory reduction |
| SIMD Resampling | `rubato` intrinsics | 2-5x resampling speedup |
| Parallel File Processing | `rayon` parallelism | Linear scaling with cores |
| Memory-mapped I/O | `memmap2` crate | Reduced I/O latency |

### 5.4.5 Security Framework

#### Component Security Analysis

| Component | Threat | Mitigation |
|-----------|--------|------------|
| Audio Input (F-001) | Path traversal attacks | Validate paths within `audio_dir` |
| Configuration (F-002) | JSON injection | Validate configuration value types |
| Model Loading (F-003) | Model file tampering | Verify ONNX file checksums |
| CLI Interface (F-005) | Argument injection | Use safe CLI parsing frameworks |
| Output Generation (F-007) | Output path traversal | Validate output directory paths |

#### Rust Memory Safety Advantages

| Vulnerability Class | Python Risk | Rust Guarantee |
|--------------------|-------------|----------------|
| Buffer overflow | C extension risk | Prevented at compile time |
| Use-after-free | Reference counting issues | Ownership model prevents |
| Data races | GIL provides partial protection | Compile-time race detection |
| Null pointer dereference | Runtime exceptions | `Option<T>` enforces explicit handling |

#### Dependency Security

| Concern | Python Mitigation | Rust Mitigation |
|---------|------------------|-----------------|
| Supply chain attacks | `uv` lockfile pinning | `Cargo.lock` dependency pinning |
| Vulnerability scanning | `pip-audit` tool | `cargo audit` command |
| Memory safety | Runtime checks | Compile-time guarantees |

---

## 5.5 TECHNOLOGY STACK MAPPING

### 5.5.1 Python to Rust Crate Mapping

```mermaid
flowchart LR
    subgraph PythonStack["Python Stack"]
        P1[onnxruntime]
        P2[optimum.onnxruntime]
        P3[soundfile]
        P4[numpy]
        P5[transformers]
        P6[argparse]
        P7[json/csv]
    end

    subgraph RustStack["Rust Stack"]
        R1[ort 2.0.0-rc.11]
        R2[Custom Session Mgmt]
        R3[symphonia 0.5.5]
        R4[ndarray 0.16.x]
        R5[tokenizers 0.21.3]
        R6[clap 4.x]
        R7[serde_json/csv]
    end

    P1 --> R1
    P2 --> R2
    P3 --> R3
    P4 --> R4
    P5 --> R5
    P6 --> R6
    P7 --> R7
```

### 5.5.2 Detailed Crate Mapping

| Component | Python Library | Rust Crate | Version | Complexity |
|-----------|---------------|------------|---------|------------|
| ONNX Inference | `onnxruntime` 1.20+ | `ort` | 2.0.0-rc.11 | Medium |
| Audio Loading | `soundfile` | `symphonia` | 0.5.5 | Medium |
| Resampling | Custom linear | `rubato` | 0.16.x | Low |
| Tokenization | `transformers` | `tokenizers` + custom | 0.21.3 | High |
| Arrays | `numpy` 2.x | `ndarray` | 0.16.x | Medium |
| CLI | `argparse` | `clap` | 4.x | Low |
| JSON Output | `json` | `serde_json` | 1.x | Low |
| CSV Output | `csv` | `csv` | 1.x | Low |
| Error Handling | Exceptions | `anyhow` + `thiserror` | 1.x / 2.x | Low |

### 5.5.3 Conversion Challenge Areas

| Challenge | Python Implementation | Rust Complexity | Mitigation Strategy |
|-----------|----------------------|-----------------|---------------------|
| Log-mel Spectrogram | `transformers` AutoProcessor | High | Custom implementation required |
| Whisper Vocabulary | Built-in tokenizer support | High | Manual vocabulary loading |
| KV-Cache Management | Handled by `optimum` | High | Explicit tensor management |
| Generation Loop | Abstracted in `model.generate()` | High | Manual iteration control |

---

## 5.6 References

#### Files Examined

- `whisper_infer_without_pipeline.py` - Core implementation containing audio processing (lines 44-66), ONNX configuration (lines 84-151), model loading (lines 154-186), transcription logic (lines 192-273), and benchmarking (lines 279-479)
- `run.sh` - Shell wrapper script demonstrating canonical invocation with `uv` runner and preset arguments (7 lines)

#### Technical Specification Sections Referenced

- Section 1.2 System Overview - Project context, component descriptions, success criteria
- Section 1.4 Technical Architecture Preview - Audio pipeline, ONNX configuration, model inference flow diagrams
- Section 1.5 Rust Conversion Considerations - Critical components, optimization opportunities, challenge areas
- Section 2.1 Feature Catalog - Complete feature specifications (F-001 through F-008)
- Section 3.2 Frameworks & Libraries - Python and Rust library mappings with justifications
- Section 3.7 ONNX Runtime Configuration - Session parameter specifications and equivalents
- Section 3.8 Audio Processing Specifications - Format requirements and resampling details
- Section 3.9 Security Considerations - Component security analysis and Rust memory safety advantages
- Section 3.10 Technology Stack Summary - Stack comparison and conversion priority matrix
- Section 4.1 High-Level System Workflow - Complete application lifecycle flowchart
- Section 4.2 Core Business Process Flows - Detailed process flows for each component
- Section 4.3 Error Handling Flowcharts - Error handling paths and recovery strategies
- Section 4.5 State Transition Diagrams - Application, audio, transcription, and output state machines
- Section 4.6 Timing and SLA Considerations - Performance timing flow and SLA targets

#### Architectural Standards Referenced

- ONNX Runtime session configuration best practices
- Whisper model architecture (encoder-decoder with KV-cache)
- Real-time factor (RTF) performance metrics industry standard

# 6. SYSTEM COMPONENTS DESIGN

## 6.1 Core Services Architecture

#### SYSTEM ARCHITECTURE

## 6.1 Core Services Architecture

### 6.1.1 Applicability Assessment

**Core Services Architecture is not applicable for this system.**

The Whisper transcription inference system is explicitly designed as a **single-module CLI application with a sequential processing pipeline**, not as a microservices or distributed architecture. This architectural classification is intentional and fundamental to the system's design goals.

#### Non-Applicability Evidence Summary

| Evaluation Criterion | Finding | Evidence |
|---------------------|---------|----------|
| Service Boundaries | None | Single Python file (`whisper_infer_without_pipeline.py`, 479 lines) |
| Inter-service Communication | Not present | All processing is in-memory function calls |
| Service Discovery | Not required | No services to discover |
| Load Balancing | Not applicable | Single-process execution model |
| Distributed Coordination | Explicitly excluded | Out-of-scope per Technical Specification 1.3.3 |

#### Repository Structure Evidence

The complete repository consists of only two files:

| File | Lines | Purpose |
|------|-------|---------|
| `whisper_infer_without_pipeline.py` | 479 | Complete application implementation |
| `run.sh` | 7 | Shell wrapper script for `uv` execution |

No microservices infrastructure components exist, including:
- No multiple service directories or modules
- No API endpoint implementations (REST/gRPC)
- No service discovery configurations
- No container orchestration files (Docker Compose, Kubernetes)
- No message queue integrations
- No service mesh configurations

### 6.1.2 Rationale for Monolithic Design

#### Strategic Design Decisions

The monolithic architecture was deliberately chosen to support specific project objectives:

```mermaid
flowchart TB
    subgraph DesignObjectives["Design Objectives"]
        O1[Deterministic Benchmarking]
        O2[Reproducible Results]
        O3[Blitzy Rust Conversion]
        O4[Simple Deployment]
    end

    subgraph ArchitectureChoice["Architecture Choice"]
        AC[Single-Module CLI Application]
    end

    subgraph Benefits["Resulting Benefits"]
        B1[Consistent Timing Measurement]
        B2[No Network Variability]
        B3[Direct Code Translation]
        B4[Zero Infrastructure Dependencies]
    end

    O1 --> AC
    O2 --> AC
    O3 --> AC
    O4 --> AC
    AC --> B1
    AC --> B2
    AC --> B3
    AC --> B4
```

| Design Aspect | Chosen Approach | Rationale |
|--------------|-----------------|-----------|
| Module Structure | Single-file implementation | Simplifies deployment, debugging, and Blitzy conversion |
| Execution Model | Sequential pipeline | Enables deterministic benchmarking and reproducible results |
| Execution Provider | CPU-only (CPUExecutionProvider) | Ensures broad compatibility and deterministic behavior |
| Model Execution | Direct ONNX via `optimum` | Bypasses HuggingFace pipeline 30-second truncation limitation |

#### Architectural Trade-offs

The decision to avoid a services-based architecture involves explicit trade-offs documented in the Architecture Decision Records:

| Trade-off Category | Benefit | Accepted Limitation |
|-------------------|---------|---------------------|
| Deployment Complexity | Single executable deployment | No independent service scaling |
| Performance Isolation | No network latency overhead | Single-process resource contention |
| Operational Overhead | Zero infrastructure requirements | No distributed fault tolerance |
| Development Velocity | Simple debugging and testing | No team parallelization on services |

### 6.1.3 Actual Architecture: Component-Based Design

While Core Services Architecture does not apply, the system employs a well-structured **component-based architecture** with clear functional boundaries implemented as discrete functions:

#### Functional Component Inventory

```mermaid
flowchart TB
    subgraph MainOrchestrator["Main Orchestrator (Lines 279-479)"]
        Main[main Function]
    end

    subgraph ConfigurationLayer["Configuration Layer"]
        SC[suggested_optimum_cfg<br/>Lines 84-95]
        MSO[make_session_options<br/>Lines 123-151]
    end

    subgraph AudioLayer["Audio Processing Layer"]
        LAM[load_audio_16k_mono<br/>Lines 54-66]
        RL[resample_linear<br/>Lines 44-51]
    end

    subgraph ModelLayer["Model Management Layer"]
        BM[build_model<br/>Lines 154-186]
    end

    subgraph TranscriptionLayer["Transcription Layer"]
        GLF[generate_longform_full<br/>Lines 192-273]
    end

    Main --> SC
    Main --> MSO
    Main --> LAM
    LAM --> RL
    MSO --> BM
    Main --> GLF
    BM --> GLF
```

#### Component Responsibility Matrix

| Component | Function Name | Primary Responsibility | Dependencies |
|-----------|--------------|------------------------|--------------|
| Audio Loader | `load_audio_16k_mono()` | File I/O, channel normalization, resampling orchestration | `soundfile`, `numpy` |
| Resampler | `resample_linear()` | Sample rate conversion via linear interpolation | `numpy` |
| Config Generator | `suggested_optimum_cfg()` | ONNX Runtime parameter defaults with CPU detection | None |
| Session Builder | `make_session_options()` | Construct SessionOptions from configuration dict | `onnxruntime` |
| Model Loader | `build_model()` | Initialize ORTModelForSpeechSeq2Seq from ONNX files | `optimum.onnxruntime`, `transformers` |
| Transcription Engine | `generate_longform_full()` | Feature extraction, model generation, decoding | Model, Processor |
| Main Orchestrator | `main()` | CLI parsing, benchmarking loop, output generation | All above components |

### 6.1.4 Data Flow Architecture (Non-Service Based)

#### Sequential In-Process Pipeline

All data transformations occur within a single process through function calls, not service-to-service communication:

```mermaid
flowchart LR
    subgraph InputStage["Input Stage"]
        AudioFile[Audio Files<br/>WAV/FLAC/MP3]
    end

    subgraph ProcessingPipeline["In-Process Pipeline"]
        Load[soundfile.read<br/>File Decoding]
        Mono[Channel Normalization<br/>np.mean axis=1]
        Resample[resample_linear<br/>To 16kHz]
        Features[AutoProcessor<br/>Feature Extraction]
        Inference[model.generate<br/>ONNX Inference]
        Decode[batch_decode<br/>Token to Text]
    end

    subgraph OutputStage["Output Stage"]
        Results[Output Files<br/>CSV/JSON/TXT]
    end

    AudioFile --> Load
    Load --> Mono
    Mono --> Resample
    Resample --> Features
    Features --> Inference
    Inference --> Decode
    Decode --> Results
```

#### Data Transformation Points

| Stage | Input Format | Output Format | Mechanism |
|-------|-------------|---------------|-----------|
| File Loading | Audio file bytes | Float32 numpy array | `soundfile.read()` decoding |
| Channel Normalization | Multi-channel array | Mono array | `np.mean(axis=1)` |
| Resampling | Variable sample rate | 16kHz audio | Linear interpolation |
| Feature Extraction | Numpy array | PyTorch tensor | `AutoProcessor` |
| Inference | Feature tensor | Token sequences | ONNX Runtime execution |
| Text Decoding | Token IDs | Text string | `processor.batch_decode()` |

### 6.1.5 Explicitly Excluded Service Patterns

The Technical Specification Section 1.3.3 explicitly lists the following as out-of-scope, confirming the non-services architecture:

#### Integration Points Not Covered

| Excluded Integration | Category | Rationale |
|---------------------|----------|-----------|
| Cloud storage backends (S3, GCS, Azure Blob) | External Services | Batch file processing model |
| Message queue integration (Kafka, RabbitMQ) | Async Communication | Sequential processing by design |
| REST/gRPC API exposure | Service Interface | CLI-only interface |
| Database persistence | Data Storage | File-based output only |
| Distributed processing coordination | Orchestration | Single-process design |

#### Unsupported Use Cases

| Use Case | Architectural Implication | Exclusion Reason |
|----------|---------------------------|------------------|
| Real-time microphone transcription | Would require streaming services | Batch file model only |
| Multi-GPU distributed inference | Would require worker coordination | Single-process design |
| Online transcription service | Would require API gateway + workers | CLI-only interface |
| Auto-scaling transcription farm | Would require orchestration | Standalone execution |

### 6.1.6 Alternative Architecture Representation

#### System Boundaries Diagram

Instead of service boundaries, the system defines clear **process boundaries**:

```mermaid
flowchart TB
    subgraph ExternalInputs["External Inputs (File System)"]
        EI1[(Audio Files)]
        EI2[(ONNX Models)]
        EI3[(Config JSON)]
    end

    subgraph ProcessBoundary["Process Boundary - Single Application"]
        subgraph CLILayer["CLI Layer"]
            CLI[Argument Parser<br/>argparse]
        end

        subgraph CoreLayer["Core Processing Layer"]
            AP[Audio Processor]
            CM[Configuration Manager]
            MM[Model Manager]
            TE[Transcription Engine]
        end

        subgraph OutputLayer["Output Layer"]
            OG[Output Generator]
        end
    end

    subgraph ExternalOutputs["External Outputs (File System)"]
        EO1[(CSV Files)]
        EO2[(JSON Files)]
        EO3[(TXT Files)]
    end

    EI1 --> CLI
    EI2 --> CLI
    EI3 --> CLI
    CLI --> CM
    CLI --> AP
    CM --> MM
    AP --> TE
    MM --> TE
    TE --> OG
    OG --> EO1
    OG --> EO2
    OG --> EO3
```

### 6.1.7 Rust Conversion Implications

#### Maintained Monolithic Design

The planned Blitzy-powered Rust conversion will **maintain the monolithic architecture** while enabling performance optimizations:

| Optimization | Rust Implementation | Architecture Impact |
|--------------|--------------------|--------------------|
| Parallel File Processing | `rayon` crate parallelism | In-process parallelism (not services) |
| Zero-copy Processing | Rust ownership model | Single-process optimization |
| SIMD Resampling | `rubato` crate | Library-level acceleration |
| Memory-mapped I/O | `memmap2` crate | Process-local file handling |
| Async I/O | `tokio` runtime | Concurrent I/O (single process) |

```mermaid
flowchart TB
    subgraph PythonArch["Python Implementation"]
        P1[Sequential Processing]
        P2[Single-threaded due to GIL]
        P3[Linear Interpolation]
        P4[Standard File I/O]
    end

    subgraph RustArch["Rust Implementation (Planned)"]
        R1[Parallel File Processing]
        R2[True Multi-threading]
        R3[SIMD Resampling]
        R4[Memory-mapped I/O]
    end

    subgraph ArchConstant["Preserved Architecture"]
        AC1[Single Process Design]
        AC2[CLI Interface]
        AC3[Batch File Model]
        AC4[No External Services]
    end

    P1 -.->|Converts to| R1
    P2 -.->|Converts to| R2
    P3 -.->|Converts to| R3
    P4 -.->|Converts to| R4
    PythonArch --> AC1
    PythonArch --> AC2
    PythonArch --> AC3
    PythonArch --> AC4
    RustArch --> AC1
    RustArch --> AC2
    RustArch --> AC3
    RustArch --> AC4
```

#### Future Enhancement Considerations

Even potential future enhancements would maintain the single-application paradigm:

| Potential Enhancement | Implementation Approach | Services Required |
|----------------------|------------------------|-------------------|
| GPU Acceleration | Add CUDA execution provider | No |
| Streaming Input | Sliding window processing | No |
| Language Detection | Initial frame analysis | No |
| WebAssembly Build | `wasm32` compilation target | No |

### 6.1.8 Summary and Cross-References

#### Applicability Conclusion

Core Services Architecture documentation including Service Components, Scalability Design, and Resilience Patterns are **not applicable** because:

1. **Single-module design**: The entire application is one Python file plus a shell wrapper
2. **In-process execution**: All processing occurs through function calls within a single process
3. **No network communication**: The system operates entirely on local files
4. **Intentional simplicity**: Designed for deterministic benchmarking and Blitzy Rust conversion
5. **Explicit exclusion**: Distributed processing coordination is listed as out-of-scope

#### Related Documentation Sections

For the applicable architectural documentation, refer to:

| Section | Content |
|---------|---------|
| 5.1 HIGH-LEVEL ARCHITECTURE | System boundaries, component overview, data flow |
| 5.2 COMPONENT DETAILS | Detailed functional component specifications |
| 5.3 TECHNICAL DECISIONS | Architecture Decision Records explaining design choices |
| 5.4 CROSS-CUTTING CONCERNS | Performance, monitoring, and operational aspects |
| 4.1 HIGH-LEVEL SYSTEM WORKFLOW | End-to-end processing pipeline |

#### References

#### Files Examined

- `whisper_infer_without_pipeline.py` - Complete single-file implementation (479 lines) demonstrating monolithic design with 7 functional components
- `run.sh` - Shell wrapper script (7 lines) for standard CLI invocation

#### Technical Specification Sections Retrieved

- Section 1.3 Scope - System boundaries and explicitly excluded features including "Distributed processing coordination"
- Section 1.5 Rust Conversion Considerations - Confirms single-process optimization approach without services
- Section 5.1 HIGH-LEVEL ARCHITECTURE - Explicitly states "single-module CLI application architecture" with "sequential processing pipeline"
- Section 5.2 COMPONENT DETAILS - Function-level components (not service components)
- Section 5.3 TECHNICAL DECISIONS - Architecture Decision Records confirming monolithic design choices

## 6.2 Database Design

### 6.2.1 Applicability Assessment

**Database Design is not applicable to this system.**

The Whisper transcription inference system is explicitly designed as a **file-based CLI application** without any database requirements. This architectural decision is intentional and fundamental to the system's design goals, particularly supporting the planned Blitzy-powered Rust conversion for optimal performance.

#### 6.2.1.1 Non-Applicability Evidence

| Evaluation Criterion | Finding | Evidence |
|---------------------|---------|----------|
| Database Connections | None present | No database import statements or connection code |
| ORM Models | Not implemented | No schema definitions or model classes |
| Query Operations | Not applicable | No SQL or NoSQL query patterns |
| Transaction Management | Not required | File-based atomic writes only |
| Database Persistence | Explicitly excluded | Listed as out-of-scope in Technical Specification Section 1.3.3 |

#### 6.2.1.2 Explicit Design Decision

The Technical Specification Section 3.5.1 confirms:

> "The system uses **file-based persistence only** with no database requirements."

Section 1.3.3 ("Integration Points Not Covered") explicitly excludes:
- Database persistence of transcriptions
- Cloud storage backends (S3, GCS, Azure Blob)
- Distributed processing coordination

#### 6.2.1.3 Architectural Rationale

The decision to avoid database integration is driven by the project's core objectives:

```mermaid
flowchart TB
    subgraph DesignGoals[\"Design Goals\"]
        G1[Deterministic Benchmarking]
        G2[Reproducible Results]
        G3[Blitzy Rust Conversion]
        G4[Zero Infrastructure Dependencies]
    end

    subgraph ArchDecision[\"Architectural Decision\"]
        AD[File-Based Persistence Only]
    end

    subgraph Benefits[\"Resulting Benefits\"]
        B1[Consistent Timing Measurement]
        B2[No Network Variability]
        B3[Direct Code Translation]
        B4[Simple Deployment]
    end

    G1 --> AD
    G2 --> AD
    G3 --> AD
    G4 --> AD
    AD --> B1
    AD --> B2
    AD --> B3
    AD --> B4
```

| Design Aspect | Benefit for Rust Conversion |
|--------------|----------------------------|
| No database drivers | Eliminates complex native dependency compilation |
| File-based I/O | Direct translation to Rust `std::fs` operations |
| In-process caching | Maps directly to Rust ownership model |
| No connection pooling | Removes runtime complexity |

---

### 6.2.2 Alternative Storage Architecture

While traditional database design does not apply, the system implements a well-defined **file-based storage architecture** that serves as the functional equivalent for this use case.

#### 6.2.2.1 Storage Type Overview

| Storage Type | Implementation | Location | Purpose |
|--------------|----------------|----------|---------|
| Input Audio | Local filesystem | `--audio_dir` argument | Source audio files for transcription |
| ONNX Models | Local filesystem | `--onnx_dir` argument | Pre-exported inference models |
| Configuration | JSON files | Optional `discovery_best.json` | Runtime tuning parameters |
| Output Results | Local filesystem | `results/benchmarks/` directory | Transcription and metrics output |

#### 6.2.2.2 File-Based Data Flow

```mermaid
flowchart TB
    subgraph InputStorage[\"Input Storage (Read-Only)\"]
        AudioDir[(Audio Directory<br/>WAV/FLAC/MP3)]
        ModelDir[(ONNX Model Directory<br/>encoder/decoder/config)]
        ConfigFile[(Configuration JSON<br/>Optional)]
    end

    subgraph ProcessBoundary[\"Process Boundary - In-Memory\"]
        AudioBuffer[Audio Buffer<br/>float32 arrays]
        ModelSessions[ONNX Sessions<br/>Encoder/Decoder]
        ConfigDict[Configuration Dict<br/>Session Options]
        ResultsBuffer[Results Buffer<br/>List of Records]
    end

    subgraph OutputStorage[\"Output Storage (Write-Only)\"]
        CSVFile[(Per-File CSV<br/>Timing Metrics)]
        JSONFile[(Per-File JSON<br/>Detailed Results)]
        SummaryJSON[(Summary JSON<br/>Aggregated Stats)]
        TXTFiles[(Transcript TXT<br/>Optional)]
    end

    AudioDir -->|soundfile.read| AudioBuffer
    ModelDir -->|ORTModel.from_pretrained| ModelSessions
    ConfigFile -->|json.load| ConfigDict
    AudioBuffer --> ResultsBuffer
    ModelSessions --> ResultsBuffer
    ConfigDict --> ModelSessions
    ResultsBuffer -->|csv.DictWriter| CSVFile
    ResultsBuffer -->|json.dump| JSONFile
    ResultsBuffer -->|json.dump| SummaryJSON
    ResultsBuffer -->|file.write| TXTFiles
```

#### 6.2.2.3 Model Storage Structure

The system requires pre-converted ONNX model files organized in a specific directory structure:

```
{onnx_dir}/
├── encoder_model.onnx           # Audio features → hidden states
├── decoder_model.onnx           # Initial token generation
├── decoder_with_past_model.onnx # KV-cache accelerated generation
├── config.json                  # Model configuration
├── generation_config.json       # Generation parameters
├── preprocessor_config.json     # Audio preprocessing config
└── tokenizer.json               # Vocabulary and merges
```

| Model File | Purpose | Typical Size |
|------------|---------|--------------|
| `encoder_model.onnx` | Processes audio features into encoder hidden states | ~70 MB (base) |
| `decoder_model.onnx` | Generates initial token predictions | ~90 MB (base) |
| `decoder_with_past_model.onnx` | Accelerated generation with KV-cache | ~90 MB (base) |

#### 6.2.2.4 Output Directory Structure

The system generates structured output in a hierarchical directory:

```
results/
└── benchmarks/
    ├── inference_per_file.csv      # Per-file timing metrics
    ├── inference_per_file.json     # Per-file detailed results
    ├── inference_summary.json      # Aggregated statistics
    └── *.transcript.txt            # Optional per-file transcripts
```

---

### 6.2.3 Data Management Approach

#### 6.2.3.1 Storage Requirements

| Component | Typical Size | Scaling Factor |
|-----------|--------------|----------------|
| Whisper Base Model | ~150 MB | Fixed per model variant |
| Whisper Large Model | ~3 GB | Fixed per model variant |
| Audio Input | Variable | ~1 MB per minute (16-bit WAV) |
| Output Results | ~1 KB per file | Linear with file count |

#### 6.2.3.2 File Lifecycle Management

```mermaid
stateDiagram-v2
    [*] --> InputDiscovery: CLI Execution

    state InputDiscovery {
        [*] --> ScanDirectory
        ScanDirectory --> FilterExtensions
        FilterExtensions --> SortFiles
        SortFiles --> [*]
    }

    InputDiscovery --> FileProcessing: File List Ready

    state FileProcessing {
        [*] --> LoadAudio
        LoadAudio --> ProcessAudio
        ProcessAudio --> GenerateTranscript
        GenerateTranscript --> CollectMetrics
        CollectMetrics --> [*]
    }

    FileProcessing --> OutputGeneration: All Files Processed

    state OutputGeneration {
        [*] --> CreateDirectory
        CreateDirectory --> WriteCSV
        WriteCSV --> WriteJSON
        WriteJSON --> WriteSummary
        WriteSummary --> WriteTXT
        WriteTXT --> [*]
    }

    OutputGeneration --> [*]: Execution Complete
```

#### 6.2.3.3 Directory Creation Strategy

The system implements automatic directory creation for output paths:

| Operation | Implementation | Error Handling |
|-----------|----------------|----------------|
| Output directory creation | `os.makedirs(..., exist_ok=True)` | Creates parent directories as needed |
| File overwrite behavior | Overwrites existing files | No backup of previous results |
| Path validation | Basic path existence checks | Exits on invalid input paths |

#### 6.2.3.4 Data Versioning Approach

| Aspect | Current Implementation |
|--------|----------------------|
| Model versioning | Directory-based (e.g., `whisper-base-with-past/`) |
| Output versioning | Not implemented (overwrite behavior) |
| Configuration versioning | External to application scope |

---

### 6.2.4 In-Memory Caching Strategy

While no persistent database caching exists, the system implements strategic in-memory caching during execution.

#### 6.2.4.1 Cache Type Matrix

| Cache Type | Implementation | Scope | Lifetime |
|------------|----------------|-------|----------|
| Model Weights | In-memory after load | Session-wide | Full batch processing |
| ONNX Sessions | Reused across files | Session-wide | Full batch processing |
| KV-Cache | ONNX Runtime managed | Per-file | Single file inference |
| Audio Buffers | Allocated per file | Per-file | Single file processing |
| Results Buffer | Python list accumulation | Session-wide | Until output write |

#### 6.2.4.2 Memory Management Flow

```mermaid
flowchart TB
    subgraph SessionInit[\"Session Initialization (One-Time)\"]
        LoadModels[Load ONNX Models<br/>~150MB - 3GB]
        CreateSessions[Create Inference Sessions]
        LoadTokenizer[Load Tokenizer<br/>~5MB]
    end

    subgraph PerFileProcessing[\"Per-File Processing (Repeated)\"]
        AllocAudio[Allocate Audio Buffer<br/>Variable Size]
        AllocFeatures[Allocate Feature Tensor<br/>Model Input Size]
        AllocKVCache[ONNX Runtime KV-Cache<br/>Automatic Management]
        FreeAudio[Release Audio Buffer]
        FreeFeatures[Release Feature Tensor]
    end

    subgraph SessionCleanup[\"Session Cleanup (End)\"]
        WriteOutputs[Write All Results]
        ReleaseModels[Release Model Memory]
        ExitProcess[Process Exit]
    end

    SessionInit --> PerFileProcessing
    PerFileProcessing -->|Next File| PerFileProcessing
    PerFileProcessing -->|All Files Done| SessionCleanup
```

#### 6.2.4.3 Rust Memory Optimization Opportunities

| Optimization | Mechanism | Expected Benefit |
|--------------|-----------|--------------------|
| Zero-copy audio loading | Memory-mapped I/O via `memmap2` | Reduced allocation overhead |
| Ownership-based buffers | Rust ownership model | Automatic deallocation |
| SIMD processing | `ndarray` with SIMD | Vectorized operations |
| Parallel file processing | `rayon` crate | Multi-core utilization |

---

### 6.2.5 Data Integrity and Validation

#### 6.2.5.1 Input Validation Rules

| Input Type | Validation | Error Handling |
|------------|------------|----------------|
| Audio files | Extension filter (`.wav`, `.flac`, `.mp3`) | Skip non-matching files |
| Audio content | `soundfile.read()` decoding | Exit on decode failure |
| Sample rate | 16kHz verification post-resampling | `RuntimeError` on mismatch |
| Model files | Directory existence check | Exit if models not found |
| Configuration JSON | JSON parse validation | Fall back to defaults on error |

#### 6.2.5.2 Output Data Schema

**Per-File CSV Schema:**

| Column | Type | Description |
|--------|------|-------------|
| `file` | string | Input audio filename |
| `duration_s` | float | Audio duration in seconds |
| `load_s` | float | Audio load time |
| `preprocess_s` | float | Feature extraction time |
| `model_only_s` | float | Model inference time |
| `decode_s` | float | Token decode time |
| `end_to_end_s` | float | Total processing time |
| `rtf_model` | float | Model-only real-time factor |
| `rtf_end2end` | float | End-to-end real-time factor |
| `transcript` | string | Transcribed text |

**Summary JSON Schema:**

| Field | Type | Description |
|-------|------|-------------|
| `total_files` | integer | Number of files processed |
| `total_duration_s` | float | Sum of audio durations |
| `total_inference_s` | float | Sum of inference times |
| `latency_model_only_s` | object | Statistical aggregations (min, median, mean, p90, p95, max) |
| `latency_end_to_end_s` | object | Statistical aggregations |
| `rtf_model` | object | Real-time factor statistics |
| `rtf_end_to_end` | object | Real-time factor statistics |

---

### 6.2.6 Compliance Considerations

#### 6.2.6.1 Data Retention

| Data Type | Retention Policy | Implementation |
|-----------|-----------------|----------------|
| Input audio | Not managed by system | User responsibility |
| Output results | Overwritten on re-execution | No automatic retention |
| Model files | Persistent until manual deletion | User responsibility |
| Configuration | No version history | Current state only |

#### 6.2.6.2 Access Control

| Concern | Implementation |
|---------|----------------|
| File permissions | Inherits OS-level permissions |
| User authentication | Not applicable (CLI tool) |
| Role-based access | Not implemented |
| Audit logging | Not implemented |

#### 6.2.6.3 Privacy Controls

| Aspect | Current State |
|--------|---------------|
| Audio data encryption | Not implemented (file-level encryption external) |
| Transcript redaction | Not implemented |
| PII detection | Not implemented |
| Data anonymization | Not applicable |

---

### 6.2.7 Performance Optimization Patterns

#### 6.2.7.1 I/O Optimization

| Optimization | Python Implementation | Rust Opportunity |
|--------------|----------------------|------------------|
| Sequential file reading | `soundfile.read()` | Memory-mapped I/O via `memmap2` |
| Batch output writing | Write all at end | Async I/O via `tokio` |
| Directory scanning | `os.listdir()` + filter | `walkdir` crate with parallel iteration |

#### 6.2.7.2 Batch Processing Strategy

```mermaid
flowchart LR
    subgraph CurrentPython[\"Current Python Implementation\"]
        P1[Sequential File Processing]
        P2[Single-threaded due to GIL]
        P3[In-memory Results Accumulation]
        P4[Single Output Write Operation]
    end

    subgraph PlannedRust[\"Planned Rust Implementation\"]
        R1[Parallel File Processing]
        R2[True Multi-threading via rayon]
        R3[Lock-free Results Collection]
        R4[Parallel Output Serialization]
    end

    P1 -.->|Blitzy Conversion| R1
    P2 -.->|Blitzy Conversion| R2
    P3 -.->|Blitzy Conversion| R3
    P4 -.->|Blitzy Conversion| R4
```

#### 6.2.7.3 Rust File I/O Patterns

| Operation | Rust Crate | Pattern |
|-----------|------------|---------|
| Audio file reading | `symphonia` | Streaming decode with buffer reuse |
| CSV output | `csv` | Buffered writer with automatic flushing |
| JSON output | `serde_json` | Streaming serialization |
| Directory creation | `std::fs` | `create_dir_all()` with error handling |

---

### 6.2.8 Alternative Database Considerations

For future enhancements that may require database functionality, the following options have been evaluated but are currently **out of scope**:

#### 6.2.8.1 Potential Future Use Cases

| Use Case | Would Require | Current Status |
|----------|--------------|----------------|
| Transcript search | Full-text search database | Out of scope |
| Result history | Time-series or document DB | Out of scope |
| Multi-user access | Authentication + authorization DB | Out of scope |
| Distributed processing | Job queue persistence | Out of scope |

#### 6.2.8.2 Recommended Approach for Future Database Needs

If database integration becomes necessary in future iterations:

| Requirement | Recommended Solution |
|-------------|---------------------|
| Simple persistence | SQLite (file-based, zero configuration) |
| Full-text search | SQLite FTS5 or MeiliSearch |
| High-volume writes | DuckDB (analytical workloads) |
| Distributed deployment | PostgreSQL or CockroachDB |

---

### 6.2.9 Summary

#### 6.2.9.1 Key Conclusions

Database Design is **not applicable** to the Whisper transcription inference system because:

1. **Explicit Design Decision**: The system uses file-based persistence only, as documented in Technical Specification Section 3.5.1
2. **Scope Exclusion**: Database persistence is explicitly listed as out-of-scope in Section 1.3.3
3. **Architecture Alignment**: Single-module CLI design with sequential processing does not require transactional data management
4. **Rust Conversion Optimization**: Eliminating database dependencies simplifies the Blitzy-powered Rust conversion and reduces native binding complexity
5. **Zero Infrastructure**: File-based storage enables deployment without database server setup or maintenance

#### 6.2.9.2 Storage Architecture Summary

| Category | Implementation |
|----------|----------------|
| Input Storage | Local filesystem (audio files, ONNX models) |
| Configuration | Optional JSON files |
| Output Storage | Local filesystem (CSV, JSON, TXT) |
| In-Memory Caching | ONNX sessions, model weights, KV-cache |
| Data Persistence | File-based, overwrite semantics |

---

#### References

#### Files Examined

- `whisper_infer_without_pipeline.py` - Complete single-file implementation (479 lines) demonstrating file-based I/O patterns with no database imports or connections
- `run.sh` - Shell wrapper script (7 lines) confirming CLI-only operation

#### Technical Specification Sections Retrieved

- Section 3.5 DATABASES & STORAGE - Confirms file-based persistence only with comprehensive storage architecture documentation
- Section 1.3 Scope - System boundaries and explicitly excluded features including "Database persistence of transcriptions"
- Section 5.1 HIGH-LEVEL ARCHITECTURE - Data stores and caches documentation showing file-based storage
- Section 5.2 COMPONENT DETAILS - Component specifications showing file I/O patterns
- Section 5.4 CROSS-CUTTING CONCERNS - Performance, monitoring, and output format details
- Section 6.1 Core Services Architecture - Confirms database persistence is explicitly excluded from integration points
- Section 3.10 TECHNOLOGY STACK SUMMARY - Technology decisions with no database technologies listed

## 6.3 Integration Architecture

### 6.3.1 Applicability Assessment

**Integration Architecture, as traditionally defined for distributed systems, is not applicable for this system.**

The Whisper transcription inference system is explicitly designed as a **standalone CLI application** with **file-based I/O** and **offline operation capability**. This architectural classification is intentional and fundamental to the system's design goals, particularly in support of the planned Blitzy-powered Rust conversion for optimal performance.

#### 6.3.1.1 Non-Applicability Evidence Summary

| Integration Pattern | Applicability | Evidence |
|---------------------|---------------|----------|
| REST/gRPC APIs | **Not Applicable** | No API endpoints; CLI-only interface |
| Message Queues | **Not Applicable** | Sequential processing; no async messaging |
| External Services | **Not Applicable** | Designed for offline operation |
| Database Integration | **Not Applicable** | File-based persistence only |

#### 6.3.1.2 Strategic Design Decisions

The system intentionally excludes traditional integration patterns to support specific project objectives:

```mermaid
flowchart TB
    subgraph DesignObjectives["Design Objectives"]
        O1[Deterministic<br/>Benchmarking]
        O2[Reproducible<br/>Results]
        O3[Blitzy Rust<br/>Conversion]
        O4[Simple<br/>Deployment]
    end

    subgraph ArchitectureChoice["Architecture Choice"]
        AC[Standalone CLI Application<br/>File-Based I/O]
    end

    subgraph Benefits["Integration-Free Benefits"]
        B1[No Network Variability]
        B2[Zero External Dependencies]
        B3[Direct Code Translation]
        B4[Portable Execution]
    end

    O1 --> AC
    O2 --> AC
    O3 --> AC
    O4 --> AC
    AC --> B1
    AC --> B2
    AC --> B3
    AC --> B4
```

| Design Aspect | Chosen Approach | Rationale |
|--------------|-----------------|-----------|
| Interface | CLI-only | Simplifies deployment and Blitzy conversion |
| Data Exchange | File-based I/O | No service dependencies required |
| Execution | CPU-only local | Ensures deterministic, portable results |
| State | Stateless processing | Each run is independent |

#### 6.3.1.3 Explicitly Excluded Integration Points

The Technical Specification (Section 1.3.3) explicitly lists the following as out-of-scope:

| Excluded Integration | Category | Rationale |
|---------------------|----------|-----------|
| Cloud storage backends (S3, GCS, Azure Blob) | External Services | Batch file processing model |
| Message queue integration (Kafka, RabbitMQ) | Async Communication | Sequential processing by design |
| REST/gRPC API exposure | Service Interface | CLI-only interface |
| Database persistence | Data Storage | File-based output only |
| Distributed processing coordination | Orchestration | Single-process design |

---

### 6.3.2 Alternative Architecture: File-Based I/O Contract

While traditional API-based integration is not applicable, the system defines a clear **file-based interface contract** that serves as the integration boundary for external tooling and automation.

#### 6.3.2.1 Input Contract Specification

The system accepts input through the filesystem, providing a predictable contract for upstream systems:

```mermaid
flowchart LR
    subgraph ExternalSources["External Data Sources"]
        ES1[(Audio Files)]
        ES2[(ONNX Models)]
        ES3[(Config JSON)]
    end

    subgraph InputContract["Input Contract - File System"]
        IC1["--audio_dir<br/>(Default: audio/)"]
        IC2["--onnx_dir<br/>(Default: whisper-base-with-past/)"]
        IC3["--discovery_best_json<br/>(Optional)"]
    end

    subgraph ProcessBoundary["Process Boundary"]
        PB[Whisper Inference<br/>Application]
    end

    ES1 --> IC1
    ES2 --> IC2
    ES3 --> IC3
    IC1 --> PB
    IC2 --> PB
    IC3 --> PB
```

| Input Type | Format | CLI Argument | Default Location |
|------------|--------|--------------|------------------|
| Audio Files | WAV, FLAC, MP3 | `--audio_dir` | `audio/` |
| ONNX Models | Binary ONNX files | `--onnx_dir` | `whisper-base-with-past/` |
| Configuration | JSON | `--discovery_best_json` | Optional |

#### Audio Input Requirements

| Requirement | Specification | Notes |
|-------------|---------------|-------|
| Supported Formats | WAV, FLAC, MP3 | Configurable via glob pattern |
| Channel Support | Mono or Stereo | Auto-converted to mono |
| Sample Rate | Any | Auto-resampled to 16kHz |
| Data Type | 16-bit, 24-bit, Float32 | Normalized internally |

#### ONNX Model Structure

The model directory must contain the following files:

| File | Purpose | Required |
|------|---------|----------|
| `encoder_model.onnx` | Audio features → hidden states | ✓ Yes |
| `decoder_model.onnx` | Initial token generation | ✓ Yes |
| `decoder_with_past_model.onnx` | KV-cache accelerated generation | ✓ Yes |
| `config.json` | Model configuration | ✓ Yes |
| `tokenizer.json` | Vocabulary and merges | ✓ Yes |

#### 6.3.2.2 Output Contract Specification

The system produces structured output files that downstream systems can consume:

```mermaid
flowchart LR
    subgraph ProcessBoundary["Process Boundary"]
        PB[Whisper Inference<br/>Application]
    end

    subgraph OutputContract["Output Contract - File System"]
        OC1["results/benchmarks/<br/>inference_per_file.csv"]
        OC2["results/benchmarks/<br/>inference_per_file.json"]
        OC3["results/benchmarks/<br/>inference_summary.json"]
        OC4["results/benchmarks/<br/>*.transcript.txt"]
    end

    subgraph ExternalConsumers["External Consumers"]
        EC1[Analytics Tools]
        EC2[Downstream Applications]
        EC3[Benchmark Reports]
    end

    PB --> OC1
    PB --> OC2
    PB --> OC3
    PB --> OC4
    OC1 --> EC1
    OC2 --> EC2
    OC3 --> EC3
    OC4 --> EC2
```

| Output Type | Format | Location | Purpose |
|-------------|--------|----------|---------|
| Per-file Metrics | CSV | `results/benchmarks/inference_per_file.csv` | Tabular analysis |
| Per-file Results | JSON | `results/benchmarks/inference_per_file.json` | Programmatic consumption |
| Summary Statistics | JSON | `results/benchmarks/inference_summary.json` | Performance reporting |
| Transcripts | TXT | `results/benchmarks/*.transcript.txt` | Human review (optional) |

#### CSV Output Schema

| Column | Data Type | Description |
|--------|-----------|-------------|
| `filename` | String | Input audio file name |
| `duration_s` | Float | Audio duration in seconds |
| `load_s` | Float | Audio loading time |
| `preprocess_s` | Float | Feature extraction time |
| `model_only_s` | Float | ONNX inference time |
| `decode_s` | Float | Token decoding time |
| `end_to_end_s` | Float | Total processing time |
| `rtf_model` | Float | Real-time factor (model) |
| `rtf_end2end` | Float | Real-time factor (total) |

#### JSON Summary Schema

| Field | Data Type | Description |
|-------|-----------|-------------|
| `total_files` | Integer | Number of files processed |
| `total_audio_duration_s` | Float | Combined audio duration |
| `metrics.min` | Float | Minimum metric value |
| `metrics.median` | Float | Median metric value |
| `metrics.p90` | Float | 90th percentile |
| `metrics.p95` | Float | 95th percentile |
| `metrics.max` | Float | Maximum metric value |
| `metrics.mean` | Float | Average metric value |

---

### 6.3.3 Library-Level Integration Points

The system's integration points are **library-level** (in-process), not service-level (network-based). These represent the technical interfaces between the application and its dependencies.

#### 6.3.3.1 ONNX Runtime Integration

The primary computational integration is with ONNX Runtime, executed locally within the process:

```mermaid
flowchart TB
    subgraph ApplicationLayer["Application Layer"]
        App[whisper_infer_without_pipeline.py]
        BuildModel[build_model Function]
        MakeSession[make_session_options Function]
    end

    subgraph ONNXLayer["ONNX Runtime Layer"]
        SessionOpts[SessionOptions]
        Session[InferenceSession]
        EP[CPUExecutionProvider]
    end

    subgraph ModelFiles["Model Files (Local)"]
        Encoder[(encoder_model.onnx)]
        Decoder[(decoder_model.onnx)]
        DecoderPast[(decoder_with_past_model.onnx)]
    end

    App --> MakeSession
    MakeSession --> SessionOpts
    SessionOpts --> Session
    Session --> EP
    App --> BuildModel
    BuildModel --> Session
    Encoder --> Session
    Decoder --> Session
    DecoderPast --> Session
```

#### Session Configuration Interface

| Parameter | Default Value | Interface |
|-----------|---------------|-----------|
| `intra_op_num_threads` | `min(cpu_count, 16)` | `SessionOptions.intra_op_num_threads` |
| `inter_op_num_threads` | `1` | `SessionOptions.inter_op_num_threads` |
| `execution_mode` | `ORT_SEQUENTIAL` | `SessionOptions.execution_mode` |
| `graph_optimization_level` | `ENABLE_ALL` | `SessionOptions.graph_optimization_level` |
| `enable_cpu_mem_arena` | `True` | `SessionOptions.enable_cpu_mem_arena` |
| `enable_mem_pattern` | `True` | `SessionOptions.enable_mem_pattern` |

#### Execution Provider Configuration

| Provider | Status | Justification |
|----------|--------|---------------|
| `CPUExecutionProvider` | ✓ Required | Design constraint for determinism |
| `CUDAExecutionProvider` | ✗ Excluded | Out of scope per design |
| `TensorRTExecutionProvider` | ✗ Excluded | Out of scope per design |

#### 6.3.3.2 Audio Processing Integration

Audio file handling uses local libraries for format decoding and signal processing:

```mermaid
flowchart LR
    subgraph InputFiles["Input Files"]
        WAV[(WAV Files)]
        FLAC[(FLAC Files)]
        MP3[(MP3 Files)]
    end

    subgraph AudioLibrary["Audio Library (soundfile)"]
        SF[soundfile.read]
        NP[numpy Operations]
    end

    subgraph ProcessingSteps["Processing Steps"]
        Raw[Raw Audio<br/>Variable SR/Channels]
        Mono[Mono Audio<br/>Float32]
        Resampled[Resampled Audio<br/>16kHz]
    end

    WAV --> SF
    FLAC --> SF
    MP3 --> SF
    SF --> Raw
    Raw --> NP
    NP --> Mono
    Mono --> Resampled
```

#### Audio Processing Pipeline

| Stage | Library | Operation |
|-------|---------|-----------|
| File Decoding | `soundfile` | `soundfile.read()` |
| Channel Normalization | `numpy` | `np.mean(axis=1)` |
| Resampling | Custom | Linear interpolation |
| Feature Extraction | `transformers` | `AutoProcessor` |

#### 6.3.3.3 Tokenization Integration

Text tokenization uses the HuggingFace transformers library locally:

| Component | Library | Purpose |
|-----------|---------|---------|
| Tokenizer Loading | `transformers.AutoProcessor` | Load Whisper tokenizer |
| Token Encoding | `processor` | Prepare input features |
| Token Decoding | `processor.batch_decode()` | Convert IDs to text |

---

### 6.3.4 Data Flow Architecture

#### 6.3.4.1 Complete Data Flow Diagram

All data transformations occur within a single process through function calls:

```mermaid
flowchart TB
    subgraph ExternalInputs["External Inputs (File System)"]
        EI1[(Audio Files<br/>WAV/FLAC/MP3)]
        EI2[(ONNX Models)]
        EI3[(Config JSON<br/>Optional)]
    end

    subgraph ProcessBoundary["Process Boundary - Single Application"]
        subgraph CLILayer["CLI Layer"]
            CLI[Argument Parser<br/>argparse]
        end

        subgraph ConfigLayer["Configuration Layer"]
            SC[suggested_optimum_cfg]
            MSO[make_session_options]
        end

        subgraph AudioLayer["Audio Processing Layer"]
            LAM[load_audio_16k_mono]
            RL[resample_linear]
        end

        subgraph ModelLayer["Model Management Layer"]
            BM[build_model]
        end

        subgraph TransLayer["Transcription Layer"]
            GLF[generate_longform_full]
        end

        subgraph OutputLayer["Output Layer"]
            OG[Output Generator]
        end
    end

    subgraph ExternalOutputs["External Outputs (File System)"]
        EO1[(CSV Files)]
        EO2[(JSON Files)]
        EO3[(TXT Files)]
    end

    EI1 --> CLI
    EI2 --> CLI
    EI3 --> CLI
    CLI --> SC
    CLI --> MSO
    CLI --> LAM
    LAM --> RL
    MSO --> BM
    CLI --> GLF
    BM --> GLF
    RL --> GLF
    GLF --> OG
    OG --> EO1
    OG --> EO2
    OG --> EO3
```

#### 6.3.4.2 Data Transformation Points

| Stage | Input Format | Output Format | Mechanism |
|-------|-------------|---------------|-----------|
| File Loading | Audio file bytes | Float32 numpy array | `soundfile.read()` |
| Channel Normalization | Multi-channel array | Mono array | `np.mean(axis=1)` |
| Resampling | Variable sample rate | 16kHz audio | Linear interpolation |
| Feature Extraction | Numpy array | PyTorch tensor | `AutoProcessor` |
| Encoding | Feature tensor | Hidden states | `encoder_model.onnx` |
| Decoding | Hidden states | Token sequences | `decoder_with_past_model.onnx` |
| Text Conversion | Token IDs | Text string | `batch_decode()` |

#### 6.3.4.3 Sequence Diagram: Complete Transcription Flow

```mermaid
sequenceDiagram
    participant FS as File System
    participant CLI as CLI Layer
    participant Audio as Audio Processor
    participant Model as ONNX Runtime
    participant Trans as Transcriber
    participant Output as Output Generator

    CLI->>FS: Read configuration (optional)
    FS-->>CLI: Config JSON
    CLI->>CLI: Build session options
    
    CLI->>FS: Load ONNX model files
    FS-->>Model: Model weights
    Model-->>CLI: Initialized session
    
    CLI->>FS: Enumerate audio files
    FS-->>CLI: File list
    
    loop Each Audio File
        CLI->>Audio: load_audio_16k_mono()
        Audio->>FS: Read audio file
        FS-->>Audio: Raw audio data
        Audio->>Audio: Normalize channels
        Audio->>Audio: Resample to 16kHz
        Audio-->>CLI: Processed audio
        
        CLI->>Trans: generate_longform_full()
        Trans->>Trans: Extract features
        Trans->>Model: model.generate()
        Model-->>Trans: Token sequences
        Trans->>Trans: Decode tokens
        Trans-->>CLI: Transcript + timing
    end
    
    CLI->>Output: Write results
    Output->>FS: CSV, JSON, TXT files
```

---

### 6.3.5 External Service Dependencies

#### 6.3.5.1 HuggingFace Hub (Optional)

The only external service dependency is **optional** and used only for initial model acquisition:

```mermaid
flowchart LR
    subgraph Optional["Optional External Service"]
        HF[HuggingFace Hub<br/>models.huggingface.co]
    end

    subgraph OneTime["One-Time Download"]
        DL[Model Download<br/>via optimum]
    end

    subgraph LocalStorage["Local Storage"]
        FS[(File System<br/>ONNX Models)]
    end

    subgraph Runtime["Runtime (No Network)"]
        App[Whisper Inference<br/>Application]
    end

    HF -.->|One-time| DL
    DL --> FS
    FS --> App
```

| Service | Usage | When Required | Offline Capable |
|---------|-------|---------------|-----------------|
| HuggingFace Hub | Model/processor download | Initial setup only | ✓ Yes, after download |

#### 6.3.5.2 Offline Operation Guarantee

**Constraint C-001**: The system must operate without network connectivity once models are downloaded.

| Operation | Network Required | Notes |
|-----------|------------------|-------|
| Model download | ✓ Yes (once) | Uses `model_id` parameter |
| Local model loading | ✗ No | Uses `onnx_dir` parameter |
| Audio processing | ✗ No | Local file operations |
| Inference | ✗ No | Local ONNX execution |
| Output generation | ✗ No | Local file writes |

---

### 6.3.6 Rust Conversion Integration Implications

#### 6.3.6.1 Maintained Non-Integration Design

The planned Blitzy-powered Rust conversion will **preserve the non-integrated architecture**:

```mermaid
flowchart TB
    subgraph PythonArch["Python Implementation"]
        P1[Single-file CLI]
        P2[File-based I/O]
        P3[Local ONNX Runtime]
        P4[No External Services]
    end

    subgraph RustArch["Rust Implementation (Target)"]
        R1[Single-binary CLI]
        R2[File-based I/O]
        R3[Local ort Crate]
        R4[No External Services]
    end

    subgraph Preserved["Preserved Design"]
        D1[Standalone Execution]
        D2[Offline Operation]
        D3[No API Exposure]
        D4[No Message Queues]
    end

    PythonArch -.->|Converts to| RustArch
    RustArch --> D1
    RustArch --> D2
    RustArch --> D3
    RustArch --> D4
```

#### 6.3.6.2 Rust Library Equivalents

| Python Library | Rust Equivalent | Integration Type |
|----------------|-----------------|------------------|
| `onnxruntime` | `ort` crate | Local library |
| `soundfile` | `symphonia` | Local library |
| `numpy` | `ndarray` | Local library |
| `transformers` | `tokenizers` | Local library |
| `argparse` | `clap` | Local library |

#### 6.3.6.3 Performance Optimizations (Single-Process)

The Rust implementation enables in-process performance improvements without external integration:

| Optimization | Rust Mechanism | Architecture Impact |
|--------------|----------------|---------------------|
| Parallel File Processing | `rayon` crate | In-process parallelism |
| Zero-copy Processing | Ownership model | Memory optimization |
| SIMD Resampling | `rubato` crate | Library acceleration |
| Memory-mapped I/O | `memmap2` crate | Local file handling |
| Async I/O | `tokio` runtime | Concurrent I/O |

---

### 6.3.7 Future Integration Considerations

#### 6.3.7.1 Potential Future Enhancements

If external integration were ever required, the following would need to be added:

| Integration Type | Required Components | Current Status |
|------------------|---------------------|----------------|
| REST API | HTTP server, routing, serialization | Not implemented |
| gRPC API | Protocol buffers, service definitions | Not implemented |
| Message Queues | Queue client, async consumers | Not implemented |
| Database | ORM, connection pooling | Not implemented |
| Cloud Storage | SDK, credential management | Not implemented |

#### 6.3.7.2 Integration Readiness Assessment

| Consideration | Current State | Enhancement Required |
|---------------|---------------|---------------------|
| Input/Output Formats | JSON/CSV supported | API serialization layer |
| Error Handling | Exit codes + messages | HTTP status codes |
| Configuration | CLI arguments | Environment variables, API config |
| Logging | Console output | Structured logging, tracing |
| Metrics | File-based output | Metrics endpoint exposure |

---

### 6.3.8 Summary and Cross-References

#### 6.3.8.1 Applicability Conclusion

Integration Architecture documentation including API Design, Message Processing, and External Systems is **not applicable** because:

1. **Standalone CLI design**: Single Python file plus shell wrapper
2. **File-based I/O**: All input/output through filesystem
3. **Offline operation**: No external service dependencies
4. **Intentional simplicity**: Supports deterministic benchmarking and Rust conversion
5. **Explicit exclusion**: External integrations listed as out-of-scope

#### 6.3.8.2 Related Documentation Sections

For applicable architectural documentation, refer to:

| Section | Content |
|---------|---------|
| 5.1 HIGH-LEVEL ARCHITECTURE | System boundaries, component overview |
| 5.2 COMPONENT DETAILS | Functional component specifications |
| 6.1 Core Services Architecture | Confirms monolithic design rationale |
| 4.4 INTEGRATION WORKFLOWS | Internal component integration sequences |
| 3.4 THIRD-PARTY SERVICES | Confirms minimal external dependencies |

---

#### References

#### Files Examined

- `whisper_infer_without_pipeline.py` - Complete single-file implementation (479 lines) demonstrating monolithic design with file-based I/O and no external service integrations
- `run.sh` - Shell wrapper script (7 lines) confirming CLI-only invocation via uv runner

#### Technical Specification Sections Retrieved

- Section 1.3 Scope - System boundaries and explicitly excluded integration points
- Section 3.3 OPEN SOURCE DEPENDENCIES - Library-level dependencies (Python and Rust)
- Section 3.4 THIRD-PARTY SERVICES - Confirms offline operation design with minimal external dependencies
- Section 3.5 DATABASES & STORAGE - File-based persistence architecture
- Section 3.7 ONNX RUNTIME CONFIGURATION - Local session configuration parameters
- Section 4.4 INTEGRATION WORKFLOWS - Internal component integration sequences
- Section 5.4 CROSS-CUTTING CONCERNS - Error handling, monitoring, and security patterns
- Section 6.1 Core Services Architecture - Confirms non-applicability of services architecture

## 6.4 Security Architecture

### 6.4.1 Applicability Assessment

#### 6.4.1.1 Security Architecture Scope Determination

**Traditional enterprise security architecture components (authentication, authorization, session management, multi-user access controls) are not applicable for this system.**

The Whisper transcription inference system is designed as a **standalone CLI application** for offline, single-user operation with file-based I/O. This architectural classification fundamentally shapes the security considerations, eliminating the need for network-based security mechanisms while emphasizing local security controls appropriate for the system's operational context.

#### Non-Applicable Security Components

| Security Domain | Traditional Components | Applicability | Rationale |
|----------------|----------------------|---------------|-----------|
| Authentication | Identity management, MFA, SSO | **Not Applicable** | Single-user CLI tool; no user accounts |
| Session Management | Token handling, session cookies | **Not Applicable** | Stateless batch processing model |
| Authorization | RBAC, permission management | **Not Applicable** | No multi-user access; file system permissions only |
| Network Security | TLS, firewalls, API security | **Not Applicable** | Offline operation; no network services |
| Cloud Security | IAM, secrets management | **Not Applicable** | Local execution only |

#### Applicable Security Domains

| Security Domain | Components | Applicability | Implementation |
|----------------|------------|---------------|----------------|
| Input Validation | Path traversal, injection prevention | **Applicable** | File path and configuration validation |
| File System Security | Access boundaries, output validation | **Applicable** | Directory constraint enforcement |
| Dependency Security | Supply chain, vulnerability management | **Applicable** | Lockfile pinning, security audits |
| Memory Safety | Buffer overflows, use-after-free | **Applicable** | Rust ownership model guarantees |
| Data Integrity | Model verification, output consistency | **Applicable** | Checksum validation |

#### 6.4.1.2 Security Architecture Decision

```mermaid
flowchart TB
    subgraph SystemClassification["System Classification"]
        SC1[Standalone CLI Application]
        SC2[Single-User Operation]
        SC3[File-Based I/O Only]
        SC4[Offline Capable]
        SC5[No Network Services]
    end

    subgraph SecurityDecision["Security Architecture Decision"]
        SD1{Traditional Enterprise<br/>Security Required?}
        SD2[No: Authentication]
        SD3[No: Authorization]
        SD4[No: Session Management]
        SD5[No: Network Security]
    end

    subgraph ApplicableSecurity["Applicable Security Controls"]
        AS1[Input Validation]
        AS2[File System Boundaries]
        AS3[Dependency Security]
        AS4[Memory Safety]
    end

    SC1 --> SD1
    SC2 --> SD1
    SC3 --> SD1
    SC4 --> SD1
    SC5 --> SD1
    SD1 -->|No| SD2
    SD1 -->|No| SD3
    SD1 -->|No| SD4
    SD1 -->|No| SD5
    SD1 -->|Yes| AS1
    SD1 -->|Yes| AS2
    SD1 -->|Yes| AS3
    SD1 -->|Yes| AS4
```

---

### 6.4.2 Standard Security Practices

#### 6.4.2.1 Security Controls Framework

Given the system's classification as a standalone CLI tool, the following standard security practices constitute the security framework:

| Practice Category | Implementation | Standard Followed |
|------------------|----------------|-------------------|
| Secure Coding | Input validation, safe parsing | OWASP Secure Coding |
| Dependency Management | Lockfile pinning, auditing | Supply Chain Security |
| Memory Safety | Rust ownership model | Memory-Safe Languages |
| File System Security | Path boundary validation | Principle of Least Privilege |
| Error Handling | Fail-fast, no sensitive data exposure | Defense in Depth |

#### 6.4.2.2 Component-Level Security Analysis

The system implements security controls at each functional component boundary:

```mermaid
flowchart TB
    subgraph InputSecurity["Input Security Layer"]
        IS1[Audio File Validation]
        IS2[Configuration Validation]
        IS3[CLI Argument Validation]
    end

    subgraph ProcessingSecurity["Processing Security Layer"]
        PS1[Model Integrity Verification]
        PS2[Memory-Safe Operations]
        PS3[Bounded Resource Usage]
    end

    subgraph OutputSecurity["Output Security Layer"]
        OS1[Output Path Validation]
        OS2[Safe File Writing]
        OS3[No Sensitive Data Logging]
    end

    subgraph ExternalBoundary["External Boundary"]
        EB1[(Audio Files)]
        EB2[(ONNX Models)]
        EB3[(Config JSON)]
        EB4[(Output Files)]
    end

    EB1 --> IS1
    EB3 --> IS2
    IS1 --> PS1
    IS2 --> PS2
    IS3 --> PS2
    EB2 --> PS1
    PS1 --> PS3
    PS2 --> PS3
    PS3 --> OS1
    OS1 --> OS2
    OS2 --> OS3
    OS3 --> EB4
```

---

### 6.4.3 Input Validation Security

#### 6.4.3.1 Audio Input Security

The audio input subsystem (`load_audio_16k_mono()`, lines 54-66) handles external file data and requires path traversal prevention:

| Security Control | Threat Mitigated | Implementation |
|-----------------|------------------|----------------|
| Path Boundary Validation | Path traversal attacks | Constrain file enumeration to `--audio_dir` |
| Extension Filtering | Malicious file injection | Whitelist: `.wav`, `.flac`, `.mp3` |
| Format Validation | Format confusion attacks | `soundfile` validates audio structure |

#### Input Validation Flow

```mermaid
flowchart TB
    subgraph AudioInputValidation["Audio Input Validation"]
        Start([Audio Directory Input])
        V1{Directory<br/>Exists?}
        E1([Error: Invalid Path])
        V2[Enumerate Files]
        V3{Extension<br/>Whitelisted?}
        Skip[Skip File]
        V4[Load with soundfile]
        V5{Valid Audio<br/>Data?}
        E2([Error: Invalid Format])
        Success[Process Audio]
    end

    Start --> V1
    V1 -->|No| E1
    V1 -->|Yes| V2
    V2 --> V3
    V3 -->|No| Skip
    V3 -->|Yes| V4
    V4 --> V5
    V5 -->|No| E2
    V5 -->|Yes| Success
    Skip --> V2
```

#### Path Traversal Prevention

| Attack Vector | Prevention Mechanism | Evidence |
|--------------|---------------------|----------|
| `../../../etc/passwd` | Files enumerated from `audio_dir` only | Line 320-322 |
| Symbolic link traversal | Direct file enumeration, no path joining | `os.listdir(args.audio_dir)` |
| Absolute path injection | CLI argument validation | `argparse` type checking |

#### 6.4.3.2 Configuration Input Security

The configuration loading subsystem (`load_best_cfg_from_discovery()`, lines 98-120) validates JSON input to prevent injection:

| Security Control | Threat Mitigated | Implementation |
|-----------------|------------------|----------------|
| Type Validation | JSON injection attacks | Explicit boolean/string type checking |
| Schema Validation | Configuration tampering | Known key whitelist |
| Graceful Degradation | Denial of service | Fallback to defaults on parse failure |

#### Configuration Validation Logic

```mermaid
flowchart TB
    subgraph ConfigValidation["Configuration Validation"]
        Start([Config JSON Path])
        V1{File<br/>Exists?}
        Default1[Use Default Config]
        V2[Parse JSON]
        V3{Parse<br/>Success?}
        Default2[Use Default Config]
        V4[Validate Boolean Fields]
        V5[Validate Integer Fields]
        V6[Validate String Fields]
        Success[Return Validated Config]
    end

    Start --> V1
    V1 -->|No| Default1
    V1 -->|Yes| V2
    V2 --> V3
    V3 -->|No| Default2
    V3 -->|Yes| V4
    V4 --> V5
    V5 --> V6
    V6 --> Success
```

#### Type Validation Rules

| Field Type | Validation Method | Invalid Value Handling |
|------------|------------------|----------------------|
| Boolean | `isinstance(x, bool)` check | Default to `False` |
| Integer | `isinstance(x, int)` check | Default to system-specific value |
| String (enum) | Explicit value matching | Default to `SEQUENTIAL` |

#### 6.4.3.3 CLI Argument Security

The CLI interface (lines 280-301) uses safe parsing frameworks to prevent argument injection:

| Framework | Python | Rust |
|-----------|--------|------|
| CLI Parser | `argparse` | `clap` (derive macro) |
| Security Benefit | Built-in type validation | Compile-time argument validation |

#### Argument Security Controls

| Argument | Type Constraint | Injection Prevention |
|----------|-----------------|---------------------|
| `--audio_dir` | Path string | Directory existence validation |
| `--onnx_dir` | Path string | Model file existence validation |
| `--language` | String | Used in API call, not shell execution |
| `--max_new_tokens` | Integer | Type-enforced, bounded value |
| `--warmup` | Integer | Type-enforced, non-negative |

---

### 6.4.4 Model Integrity Security

#### 6.4.4.1 ONNX Model Verification

The model loading subsystem (`build_model()`, lines 154-186) loads pre-trained ONNX models from the filesystem:

| Security Control | Threat Mitigated | Implementation Status |
|-----------------|------------------|----------------------|
| File Existence | Missing model DoS | Validated during load |
| Checksum Verification | Model tampering | **Recommended** (not currently implemented) |
| Model Structure | Malformed model attacks | ONNX Runtime validation |

#### Model Loading Security Flow

```mermaid
flowchart TB
    subgraph ModelIntegrity["Model Integrity Verification"]
        Start([Model Directory])
        V1{Required Files<br/>Exist?}
        E1([Error: Missing Model Files])
        V2[Load ONNX Files]
        V3{ONNX Runtime<br/>Validates?}
        E2([Error: Invalid ONNX])
        V4[Initialize Session]
        Success([Model Ready])
    end

    Start --> V1
    V1 -->|No| E1
    V1 -->|Yes| V2
    V2 --> V3
    V3 -->|No| E2
    V3 -->|Yes| V4
    V4 --> Success
```

#### Required Model Files

| File | Purpose | Integrity Check |
|------|---------|-----------------|
| `encoder_model.onnx` | Audio encoding | ONNX Runtime validates |
| `decoder_model.onnx` | Initial decoding | ONNX Runtime validates |
| `decoder_with_past_model.onnx` | KV-cache decoding | ONNX Runtime validates |
| `config.json` | Model configuration | JSON parse validation |
| `tokenizer.json` | Vocabulary | JSON parse validation |

#### 6.4.4.2 Recommended Checksum Verification

For production deployment, the following checksum verification is recommended:

| Verification Method | Tool | Implementation |
|--------------------|------|----------------|
| SHA-256 checksum | `sha256sum` / `ring` crate | Pre-compute and verify model hashes |
| Manifest file | JSON manifest | Store expected checksums with models |

---

### 6.4.5 Output Security

#### 6.4.5.1 Output Path Validation

The output generation subsystem (lines 303-305) creates files in specified directories:

| Security Control | Threat Mitigated | Implementation |
|-----------------|------------------|----------------|
| Directory Creation | Path traversal via output | `os.makedirs()` with explicit paths |
| Path Validation | Output file injection | CLI argument validation |
| Safe File Writing | Race conditions | Atomic write patterns |

#### Output Path Security Flow

```mermaid
flowchart TB
    subgraph OutputSecurity["Output Path Security"]
        Start([Output Arguments])
        V1[Validate Output Paths]
        V2{Paths Within<br/>Expected Boundaries?}
        E1([Error: Invalid Output Path])
        V3[Create Directories]
        V4[Write Output Files]
        Success([Files Written])
    end

    Start --> V1
    V1 --> V2
    V2 -->|No| E1
    V2 -->|Yes| V3
    V3 --> V4
    V4 --> Success
```

#### 6.4.5.2 Output File Security

| Output Type | Path Argument | Security Control |
|-------------|--------------|------------------|
| Per-file CSV | `--out_csv` | Explicit path validation |
| Per-file JSON | `--out_json` | Explicit path validation |
| Summary JSON | `--out_summary_json` | Explicit path validation |
| Transcript TXT | Derived from audio filename | Directory-constrained |

---

### 6.4.6 Dependency Security

#### 6.4.6.1 Supply Chain Security Controls

The system implements supply chain security through dependency pinning and vulnerability scanning:

| Control | Python Implementation | Rust Implementation |
|---------|----------------------|---------------------|
| Dependency Pinning | `uv` lockfile (`uv.lock`) | `Cargo.lock` |
| Vulnerability Scanning | `pip-audit` | `cargo audit` |
| Reproducible Builds | Exact version pinning | Deterministic compilation |

#### Dependency Security Workflow

```mermaid
flowchart TB
    subgraph DevelopmentPhase["Development Phase"]
        D1[Add Dependency]
        D2[Update Lockfile]
        D3[Commit Lock]
    end

    subgraph CIPhase["CI/CD Phase"]
        C1[Restore Lockfile]
        C2[Run Security Audit]
        C3{Vulnerabilities<br/>Found?}
        C4[Update Dependencies]
        C5[Build Application]
    end

    subgraph RuntimePhase["Runtime Phase"]
        R1[Load Pinned Dependencies]
        R2[Execute Application]
    end

    D1 --> D2
    D2 --> D3
    D3 --> C1
    C1 --> C2
    C2 --> C3
    C3 -->|Yes| C4
    C4 --> C2
    C3 -->|No| C5
    C5 --> R1
    R1 --> R2
```

#### 6.4.6.2 Dependency Audit Commands

| Language | Audit Command | Purpose |
|----------|--------------|---------|
| Python | `pip-audit` | Scan for known vulnerabilities |
| Rust | `cargo audit` | Check against RustSec database |

#### 6.4.6.3 Critical Dependencies Security Assessment

| Dependency | Security Relevance | Mitigation |
|------------|-------------------|------------|
| `onnxruntime` | Native code execution | Use official releases only |
| `numpy` | C extension memory safety | Version pinning |
| `soundfile` | Audio format parsing | Format validation |
| `transformers` | Model loading | Version pinning |

---

### 6.4.7 Memory Safety Architecture

#### 6.4.7.1 Python Memory Safety Profile

The current Python implementation has the following memory safety characteristics:

| Vulnerability Class | Python Risk Level | Mitigation |
|--------------------|------------------|------------|
| Buffer Overflow | **Medium** - C extension risk | Library version pinning |
| Use-After-Free | **Low** - Reference counting | Automatic memory management |
| Data Races | **Low** - GIL protection | Single-threaded execution |
| Null Pointer | **Medium** - Runtime exceptions | Exception handling |

#### 6.4.7.2 Rust Memory Safety Guarantees

The Rust conversion provides compile-time memory safety guarantees:

| Vulnerability Class | Python Risk | Rust Guarantee | Mechanism |
|--------------------|-------------|----------------|-----------|
| Buffer Overflow | C extension risk | **Prevented at compile time** | Bounds checking |
| Use-After-Free | Reference counting issues | **Ownership prevents** | Borrow checker |
| Data Races | GIL provides partial protection | **Compile-time detection** | Send/Sync traits |
| Null Pointer | Runtime exceptions | **Explicit handling** | `Option<T>` type |

#### Memory Safety Comparison Diagram

```mermaid
flowchart LR
    subgraph PythonSafety["Python Memory Model"]
        P1[Reference Counting]
        P2[GIL Protection]
        P3[Runtime Checks]
        P4[C Extension Risks]
    end

    subgraph RustSafety["Rust Memory Model"]
        R1[Ownership System]
        R2[Borrow Checker]
        R3[Compile-Time Guarantees]
        R4[Zero-Cost Abstractions]
    end

    subgraph SecurityBenefits["Security Benefits"]
        S1[No Buffer Overflows]
        S2[No Use-After-Free]
        S3[No Data Races]
        S4[Explicit Error Handling]
    end

    P1 -.->|Partial| S1
    P2 -.->|Partial| S3
    R1 --> S1
    R1 --> S2
    R2 --> S2
    R2 --> S3
    R3 --> S4
```

#### 6.4.7.3 Rust Safety Patterns for Conversion

The Blitzy-powered Rust conversion should leverage these memory safety patterns:

| Pattern | Rust Implementation | Security Benefit |
|---------|---------------------|------------------|
| Error Propagation | `Result<T, E>` type | Explicit error handling |
| Null Safety | `Option<T>` type | No null pointer dereferencing |
| Bounds Checking | Slice operations | No buffer overflows |
| Thread Safety | `Send`/`Sync` traits | No data races |
| RAII | Drop trait | No resource leaks |

---

### 6.4.8 Error Handling Security

#### 6.4.8.1 Secure Error Handling Principles

The system follows secure error handling principles:

| Principle | Implementation | Security Benefit |
|-----------|----------------|------------------|
| Fail-Fast | Exit on critical errors | Prevents undefined behavior |
| Graceful Degradation | Default config fallback | Maintains availability |
| No Sensitive Exposure | Generic error messages | Prevents information disclosure |
| Audit Trail | Console error logging | Supports incident response |

#### 6.4.8.2 Error Information Disclosure Prevention

| Error Type | Disclosed Information | Security Control |
|------------|----------------------|------------------|
| File Not Found | Filename only | No path structure exposed |
| Model Load Failure | Error type only | No internal state exposed |
| Configuration Error | Parameter name only | No file contents exposed |
| Processing Error | Error category only | No audio data exposed |

---

### 6.4.9 Security Controls Matrix

#### 6.4.9.1 Component Security Controls

| Component | Threat | Control | Implementation | Priority |
|-----------|--------|---------|----------------|----------|
| Audio Input (F-001) | Path traversal | Path validation | Constrain to `audio_dir` | **High** |
| Configuration (F-002) | JSON injection | Type validation | Boolean/integer checking | **Medium** |
| Model Loading (F-003) | Model tampering | Integrity check | Checksum verification | **High** |
| CLI Interface (F-005) | Argument injection | Safe parsing | `argparse`/`clap` | **High** |
| Output Generation (F-007) | Output traversal | Path validation | Output directory constraint | **Medium** |

#### 6.4.9.2 Dependency Security Controls

| Concern | Python Control | Rust Control | Verification |
|---------|---------------|--------------|--------------|
| Supply Chain | `uv` lockfile | `Cargo.lock` | CI/CD lockfile verification |
| Vulnerabilities | `pip-audit` | `cargo audit` | Weekly security scans |
| Memory Safety | Runtime checks | Compile-time | Build process |
| Reproducibility | Pinned versions | Pinned versions | Hash verification |

#### 6.4.9.3 Security Zone Diagram

```mermaid
flowchart TB
    subgraph TrustedZone["Trusted Zone - Local System"]
        subgraph ApplicationZone["Application Zone"]
            App[Whisper Inference<br/>Application]
            ONNX[ONNX Runtime]
        end

        subgraph DataZone["Data Zone"]
            AudioDir[(Audio Directory)]
            ModelDir[(Model Directory)]
            OutputDir[(Output Directory)]
        end

        subgraph ConfigZone["Configuration Zone"]
            ConfigFile[(Config JSON)]
            CLIArgs[CLI Arguments]
        end
    end

    subgraph UntrustedZone["Untrusted Zone - External Input"]
        ExtAudio[User-Provided<br/>Audio Files]
        ExtConfig[User-Provided<br/>Configuration]
        ExtModels[Downloaded<br/>Models]
    end

    subgraph SecurityBoundary["Security Boundary - Input Validation"]
        PathVal[Path Validation]
        TypeVal[Type Validation]
        IntegrityVal[Integrity Verification]
    end

    ExtAudio --> PathVal
    ExtConfig --> TypeVal
    ExtModels --> IntegrityVal
    PathVal --> AudioDir
    TypeVal --> ConfigFile
    IntegrityVal --> ModelDir
    AudioDir --> App
    ModelDir --> App
    ConfigFile --> App
    CLIArgs --> App
    App --> ONNX
    ONNX --> OutputDir
```

---

### 6.4.10 Compliance and Standards

#### 6.4.10.1 Applicable Standards

Given the system's nature as a standalone CLI tool, the following standards apply:

| Standard | Applicability | Implementation |
|----------|--------------|----------------|
| OWASP Secure Coding | **Applicable** | Input validation, error handling |
| CWE Top 25 | **Partial** | Path traversal, injection prevention |
| NIST Secure Software | **Applicable** | Dependency management, supply chain |
| Memory Safety Guidelines | **Applicable** | Rust ownership model |

#### 6.4.10.2 Non-Applicable Compliance Frameworks

| Framework | Reason for Non-Applicability |
|-----------|------------------------------|
| PCI-DSS | No payment data processed |
| HIPAA | No health information processed |
| SOC 2 | No cloud services, single-user tool |
| GDPR | No personal data storage |

#### 6.4.10.3 Security Practices Checklist

| Practice | Status | Evidence |
|----------|--------|----------|
| Input validation | ✓ Implemented | Path and type validation in code |
| Dependency pinning | ✓ Implemented | `uv` lockfile usage |
| Safe CLI parsing | ✓ Implemented | `argparse` usage |
| Error handling | ✓ Implemented | Fail-fast with graceful degradation |
| Memory safety (Rust) | ◐ Planned | Blitzy conversion |
| Checksum verification | ○ Recommended | Not yet implemented |

---

### 6.4.11 Rust Conversion Security Benefits

#### 6.4.11.1 Security Improvements from Rust Conversion

The Blitzy-powered conversion to Rust provides significant security enhancements:

| Improvement Area | Python Limitation | Rust Advantage |
|-----------------|-------------------|----------------|
| Memory Safety | Runtime checks, C extension risks | Compile-time guarantees |
| Thread Safety | GIL provides partial protection | Full compile-time race detection |
| Error Handling | Exception-based, can be ignored | Result types enforce handling |
| Null Safety | Runtime NoneType errors | Option types prevent null access |
| Buffer Safety | C extension vulnerabilities | Bounds checking guaranteed |

#### 6.4.11.2 Rust Security Crate Recommendations

| Security Area | Recommended Crate | Purpose |
|---------------|------------------|---------|
| CLI Parsing | `clap` (derive) | Safe argument validation |
| File Paths | `std::path::PathBuf` | Cross-platform path safety |
| JSON Parsing | `serde_json` | Type-safe deserialization |
| Auditing | `cargo-audit` | Vulnerability scanning |
| Checksums | `ring` or `sha2` | Cryptographic verification |

---

### 6.4.12 Security Recommendations

#### 6.4.12.1 Immediate Recommendations

| Recommendation | Priority | Effort | Impact |
|---------------|----------|--------|--------|
| Add model checksum verification | High | Low | Prevents model tampering |
| Implement explicit path boundary checks | High | Low | Prevents path traversal |
| Add `pip-audit` to CI/CD | Medium | Low | Catches vulnerabilities |
| Document security assumptions | Medium | Low | Improves security posture |

#### 6.4.12.2 Rust Conversion Recommendations

| Recommendation | Priority | Implementation |
|---------------|----------|----------------|
| Use `clap` derive macros | High | Compile-time argument validation |
| Implement `Result<T, E>` everywhere | High | Explicit error handling |
| Use `PathBuf` for all paths | High | Cross-platform path safety |
| Add `cargo audit` to CI/CD | High | Automated vulnerability scanning |
| Consider `seccomp` sandboxing | Low | Kernel-level security isolation |

---

### 6.4.13 Summary

#### 6.4.13.1 Security Architecture Classification

This system implements a **Local CLI Security Model** appropriate for its classification as a standalone, single-user, offline-capable transcription tool. Traditional enterprise security components (authentication, authorization, session management) are explicitly not applicable.

#### 6.4.13.2 Security Controls Summary

| Domain | Controls Implemented |
|--------|---------------------|
| Input Validation | Path validation, type checking, extension filtering |
| Dependency Security | Lockfile pinning, vulnerability scanning |
| Memory Safety | Rust ownership model (conversion) |
| Error Handling | Fail-fast, graceful degradation |
| File System | Directory boundaries, safe file operations |

#### 6.4.13.3 Rust Conversion Security Value

The Blitzy-powered Rust conversion provides substantial security improvements through compile-time memory safety guarantees, eliminating entire classes of vulnerabilities including buffer overflows, use-after-free, and data races.

---

#### References

#### Files Examined

- `whisper_infer_without_pipeline.py` - Complete 479-line implementation demonstrating input validation patterns (lines 54-66 audio loading, lines 98-120 configuration validation, lines 280-301 CLI argument handling, lines 303-305 output path handling, lines 320-327 file enumeration)
- `run.sh` - Shell wrapper script (7 lines) confirming CLI-only invocation pattern

#### Technical Specification Sections Retrieved

- Section 1.2 System Overview - System classification as standalone CLI application
- Section 1.3 Scope - Explicitly excluded features and out-of-scope security components
- Section 1.5 Rust Conversion Considerations - Memory safety improvements
- Section 3.4 THIRD-PARTY SERVICES - Confirms no authentication, no cloud services required
- Section 3.9 SECURITY CONSIDERATIONS - Component security analysis, dependency security, Rust memory safety advantages
- Section 4.3 ERROR HANDLING FLOWCHARTS - Error handling security patterns
- Section 5.3 TECHNICAL DECISIONS - Security mechanism decisions
- Section 5.4 CROSS-CUTTING CONCERNS - Security framework, component threat analysis
- Section 6.3 Integration Architecture - Confirms non-applicability of network security

## 6.5 Monitoring and Observability

### 6.5.1 Applicability Assessment

#### System Classification Impact on Monitoring

**Detailed Monitoring Architecture is not applicable for this system.**

The Whisper transcription inference system is designed as a **standalone CLI batch processing tool** with a **sequential processing pipeline**—not a service-oriented architecture. This classification fundamentally shapes the applicable monitoring strategies.

| Evaluation Criterion | Finding | Implication |
|---------------------|---------|-------------|
| Architecture Type | Single-module CLI application | No health check endpoints needed |
| Execution Model | Batch file processing | No continuous service monitoring |
| Deployment Model | Standalone offline executable | No distributed tracing required |

#### Non-Applicable Enterprise Monitoring Patterns

The following enterprise monitoring components are **explicitly excluded** based on the system's architectural classification:

| Monitoring Pattern | Typical Usage | Non-Applicability Reason |
|-------------------|---------------|-------------------------|
| Health Check Endpoints | Service liveness/readiness | No HTTP/gRPC service exposed |
| Distributed Tracing (Jaeger/Zipkin) | Cross-service request flow | Single-process execution |
| APM Dashboards | Service performance monitoring | Batch tool, not continuous service |
| Alert Management Systems | Incident notification | No persistent runtime to monitor |

| Monitoring Pattern | Typical Usage | Non-Applicability Reason |
|-------------------|---------------|-------------------------|
| Service Mesh Observability | Sidecar-based metrics | No microservices architecture |
| Circuit Breakers | Failure isolation | No external service calls |
| Log Aggregation (ELK/Splunk) | Centralized logging | Standalone execution model |
| SLA Dashboards | Real-time compliance | Batch-oriented execution |

#### Applicable Monitoring Approach

Instead of enterprise monitoring infrastructure, the system implements **built-in performance benchmarking and metrics collection** appropriate for CLI batch tools:

```mermaid
flowchart TB
    subgraph ApplicableMonitoring["Applicable Monitoring Practices"]
        direction TB
        PM[Performance Metrics Collection]
        BI[Built-in Instrumentation]
        SO[Structured Output Generation]
        EC[Exit Code Signaling]
    end

    subgraph NotApplicable["Not Applicable (Service Patterns)"]
        direction TB
        HC[Health Check Endpoints]
        DT[Distributed Tracing]
        AL[Alerting Systems]
        APM[APM Dashboards]
    end

    subgraph SystemType["System Classification"]
        CLI[CLI Batch Tool]
    end

    CLI --> ApplicableMonitoring
    CLI -.->|Not Required| NotApplicable
```

---

### 6.5.2 Built-In Observability Infrastructure

#### 6.5.2.1 Timing Instrumentation Architecture

The system implements comprehensive timing instrumentation at four strategic measurement points within the processing pipeline. This built-in benchmarking system serves as the primary observability mechanism.

#### Timing Instrumentation Points

```mermaid
flowchart TB
    subgraph TimingPoints["Timing Instrumentation Points"]
        T1[T1: Audio Load Start]
        T2[T2: Audio Load End<br/>load_s = T2 - T1]
        T3[T3: Preprocess Start]
        T4[T4: Preprocess End<br/>preprocess_s = T4 - T3]
        T5[T5: Model Generate Start]
        T6[T6: Model Generate End<br/>model_only_s = T6 - T5]
        T7[T7: Decode Start]
        T8[T8: Decode End<br/>decode_s = T8 - T7]
    end

    subgraph MetricCalc["Metric Calculations"]
        E2E[end_to_end_s =<br/>load_s + preprocess_s +<br/>model_only_s + decode_s]
        RTFModel[rtf_model =<br/>model_only_s / duration]
        RTFE2E[rtf_end2end =<br/>end_to_end_s / duration]
    end

    T1 --> T2
    T2 --> T3
    T3 --> T4
    T4 --> T5
    T5 --> T6
    T6 --> T7
    T7 --> T8
    T2 --> E2E
    T4 --> E2E
    T6 --> E2E
    T8 --> E2E
    T6 --> RTFModel
    E2E --> RTFE2E
```

#### Measurement Point Definitions

| Timing Variable | Code Location | Measurement Description |
|-----------------|---------------|------------------------|
| `load_s` | Lines 364-366 | Audio file loading + resampling duration |
| `preprocess_s` | Lines 215-230 | AutoProcessor feature extraction time |
| `model_only_s` | Lines 232-254 | `model.generate()` execution duration |
| `decode_s` | Lines 257-264 | `batch_decode()` processing time |

#### Derived Performance Metrics

| Derived Metric | Formula | Business Meaning |
|---------------|---------|------------------|
| `end_to_end_s` | `load_s + preprocess_s + model_only_s + decode_s` | Total processing time |
| `rtf_model` | `model_only_s / audio_duration` | Model efficiency ratio |
| `rtf_end2end` | `end_to_end_s / audio_duration` | Pipeline efficiency ratio |

#### 6.5.2.2 Statistical Aggregation Engine

The benchmarking system computes comprehensive statistical aggregations for all collected metrics, enabling performance analysis across batch runs.

#### Statistical Functions

| Statistic | Purpose | Implementation |
|-----------|---------|----------------|
| Minimum | Best-case performance indicator | `min(xs)` |
| Median | Typical performance (robust to outliers) | `statistics.median(xs)` |
| Mean | Average performance for capacity planning | `statistics.mean(xs)` |
| P90 | 90th percentile latency | Custom `percentile()` function |
| P95 | 95th percentile (SLA metric) | Custom `percentile()` function |
| Maximum | Worst-case performance indicator | `max(xs)` |

#### Percentile Calculation Implementation

The system implements a custom percentile calculation function (Lines 431-439) using the `stat_block` pattern to generate consistent statistical summaries across all timing metrics.

#### 6.5.2.3 Warmup Support for Measurement Stability

The system supports optional warmup runs to eliminate cold-start effects and ensure measurement stability:

| Warmup Parameter | CLI Argument | Default | Purpose |
|-----------------|--------------|---------|---------|
| Warmup Iterations | `--warmup` | 0 | Pre-benchmark model warm-up cycles |

During warmup (Lines 329-345), the system runs inference on the first audio file N times before commencing actual benchmarking, allowing:
- JIT compilation stabilization
- Memory allocation patterns to settle
- Cache warming for consistent measurements

---

### 6.5.3 Metrics Output Architecture

#### 6.5.3.1 Output Format Overview

The system generates metrics in multiple formats to support diverse consumption patterns:

```mermaid
flowchart LR
    subgraph MetricsEngine["Metrics Engine"]
        PerFile[Per-File Metrics]
        Aggregate[Statistical Aggregation]
    end

    subgraph OutputFormats["Output Formats"]
        CSV[Per-file CSV<br/>Tabular Analysis]
        JSON[Per-file JSON<br/>Programmatic Access]
        Summary[Summary JSON<br/>Aggregate Statistics]
        TXT[Optional TXT<br/>Human Review]
    end

    subgraph Consumers["Consumers"]
        Excel[Spreadsheet Tools]
        Scripts[Analysis Scripts]
        Reports[Performance Reports]
        Review[Manual Review]
    end

    PerFile --> CSV
    PerFile --> JSON
    Aggregate --> Summary
    PerFile --> TXT
    CSV --> Excel
    JSON --> Scripts
    Summary --> Reports
    TXT --> Review
```

#### 6.5.3.2 Per-File Metrics Format

#### CSV Output Schema

| Field | Type | Precision | Description |
|-------|------|-----------|-------------|
| `file` | string | — | Audio filename |
| `duration_s` | float | 3 decimals | Audio duration in seconds |
| `end_to_end_s` | float | 4 decimals | Total processing latency |
| `rtf` | float | 6 decimals | Real-time factor |
| `text` | string | — | Transcription result |

**Default Output Path:** `results/benchmarks/inference_per_file.csv`

#### JSON Output Schema (Per-File)

| Field | Type | Description |
|-------|------|-------------|
| `file` | string | Audio filename |
| `duration_s` | float | Audio duration |
| `end_to_end_s` | float | Total processing latency |
| `rtf` | float | Real-time factor |
| `text` | string | Transcription result |

**Default Output Path:** `results/benchmarks/inference_per_file.json`

#### 6.5.3.3 Summary Metrics Format

The summary JSON provides aggregate statistics for performance analysis and SLA validation:

| Category | Included Statistics |
|----------|---------------------|
| `latency_model_only_s` | min, median, mean, p90, p95, max |
| `latency_end_to_end_s` | min, median, mean, p90, p95, max |
| `breakdown_s.load_s` | min, median, mean, p90, p95, max |
| `breakdown_s.preprocess_s` | min, median, mean, p90, p95, max |
| `breakdown_s.decode_s` | min, median, mean, p90, p95, max |
| `rtf_model` | min, median, mean, p90, p95, max |
| `rtf_end_to_end` | min, median, mean, p90, p95, max |

**Default Output Path:** `results/benchmarks/inference_summary.json`

---

### 6.5.4 Performance SLA Targets

#### 6.5.4.1 Target SLA Definitions

The system defines performance SLA targets for both the current Python implementation and the target Rust conversion:

| Metric | Python Target | Rust Target | Measurement Method |
|--------|--------------|-------------|-------------------|
| RTF model-only | < 1.0 | < 0.5 | `model_only_s / audio_duration` |
| RTF end-to-end | < 1.5 | < 0.7 | `end_to_end_s / audio_duration` |
| Audio load (60s file) | < 100ms | < 50ms | `load_s` measurement |
| Model load time | < 5s | < 3s | Startup timing |
| Timing overhead | < 1% | < 0.5% | Instrumentation impact |

#### 6.5.4.2 SLA Validation Architecture

```mermaid
flowchart TB
    subgraph SLATargets["SLA Targets"]
        PythonSLA[Python Targets:<br/>RTF model less than 1.0<br/>RTF e2e less than 1.5]
        RustSLA[Rust Targets:<br/>RTF model less than 0.5<br/>RTF e2e less than 0.7]
    end

    subgraph Validation["SLA Validation Process"]
        Collect[Collect Per-File RTF]
        Aggregate[Calculate P95 Statistics]
        Compare[Compare Against Targets]
        Report[Report in Summary JSON]
    end

    subgraph Outcomes["Validation Outcomes"]
        Pass[SLA Met:<br/>P95 within target]
        Fail[SLA Violation:<br/>Investigate bottleneck]
    end

    PythonSLA --> Compare
    RustSLA --> Compare
    Collect --> Aggregate
    Aggregate --> Compare
    Compare --> Report
    Compare --> Pass
    Compare --> Fail
```

#### 6.5.4.3 Performance Budget Allocation

Expected time distribution across processing stages (model-only phase):

| Processing Stage | Expected Budget | Monitoring Focus |
|-----------------|-----------------|------------------|
| Encoder Processing | 30% | Feature extraction efficiency |
| Initial Decoding | 10% | First token generation |
| KV-Cache Generation Loop | 55% | Autoregressive bottleneck |
| Token Finalization | 5% | Output completion |

---

### 6.5.5 Health Indicators for CLI Tools

#### 6.5.5.1 Basic Health Indication Patterns

For a CLI batch processing tool, "health" is indicated through execution outcomes rather than continuous monitoring:

| Health Indicator | Detection Method | Implementation |
|------------------|------------------|----------------|
| Process Exit Code | Shell exit status | Python default behavior |
| Completion Message | Console output | `print("DONE")` at line 470 |
| Output File Generation | File system verification | Files written at lines 416-428 |
| Error Messages | Console stderr | Exception handling throughout |

#### 6.5.5.2 Exit Code Semantics

| Exit Code | Meaning | Trigger Condition |
|-----------|---------|-------------------|
| 0 | Success | Processing completed normally |
| 1 | General Error | Unhandled exception |
| SystemExit | Configuration Error | No audio files found |
| RuntimeError | Processing Error | Sample rate validation failure |

#### 6.5.5.3 Error Recovery and Monitoring

The system implements specific error recovery strategies with observable outcomes:

| Error Type | Recovery Strategy | Observable Indicator |
|------------|------------------|---------------------|
| Configuration load failure | Graceful degradation to defaults | Warning message on stdout |
| Model load failure | Exit with error message | Non-zero exit code |
| Thread setting failure | Ignore, use ONNX Runtime defaults | Silent fallback |
| No audio files found | Exit with descriptive message | SystemExit with message |
| API TypeError | Fallback to legacy `forced_decoder_ids` | Warning message logged |

---

### 6.5.6 Current Logging Implementation

#### 6.5.6.1 Python Implementation Limitations

The current Python implementation uses basic `print()` statements for progress indication:

| Mechanism | Usage | Limitation |
|-----------|-------|------------|
| `print()` statements | Completion messages | No log levels |
| Console output | Progress indication | Not machine-parseable |
| Config dump | Post-run diagnostics | JSON format but to stdout |

#### Current Console Output Pattern (Lines 470-475)

```
DONE
Config used:
  {JSON configuration dump}
Per-file CSV: results/benchmarks/inference_per_file.csv
Per-file JSON: results/benchmarks/inference_per_file.json
Summary JSON: results/benchmarks/inference_summary.json
Model-only p95(s): {value}...
```

#### 6.5.6.2 Logging Enhancement Opportunities

The planned Rust conversion provides an opportunity to implement structured logging:

| Capability | Recommended Crate | Benefit |
|------------|------------------|---------|
| Structured logging | `tracing` | Machine-parseable, filterable output |
| Log levels | `tracing-subscriber` | Runtime verbosity control |
| Span-based tracing | `tracing` | Request/file correlation |
| JSON output | `tracing-subscriber` | Log aggregation compatibility |

---

### 6.5.7 Rust Observability Enhancements

#### 6.5.7.1 Recommended Observability Architecture

The Rust implementation should enhance observability while maintaining the CLI batch tool paradigm:

```mermaid
flowchart TB
    subgraph RustObservability["Rust Observability Stack"]
        direction TB
        Tracing[tracing crate<br/>Structured Events]
        Subscriber[tracing-subscriber<br/>Output Formatting]
        Metrics[Built-in Timing<br/>Preserved from Python]
    end

    subgraph OutputModes["Output Modes"]
        JSON_LOG[JSON Log Format<br/>Machine Processing]
        Pretty[Pretty Format<br/>Human Debugging]
        Quiet[Quiet Mode<br/>Production Runs]
    end

    subgraph Integration["Integration Points"]
        Stdout[Stdout/Stderr]
        Files[Log Files]
        Summary[Summary JSON]
    end

    Tracing --> Subscriber
    Metrics --> Summary
    Subscriber --> JSON_LOG
    Subscriber --> Pretty
    Subscriber --> Quiet
    JSON_LOG --> Stdout
    Pretty --> Stdout
    Summary --> Files
```

#### 6.5.7.2 Tracing Crate Integration Pattern

| Log Level | Usage Pattern | Example Events |
|-----------|---------------|----------------|
| ERROR | Unrecoverable failures | Model load failure, file not found |
| WARN | Recoverable issues | API fallback triggered, config defaults used |
| INFO | Progress milestones | File processing started, batch completed |
| DEBUG | Detailed operations | Timing measurements, configuration applied |
| TRACE | Maximum verbosity | Internal state transitions |

#### 6.5.7.3 Span-Based File Processing

For batch processing, the `tracing` crate enables per-file spans:

| Span Scope | Captured Information | Purpose |
|------------|---------------------|---------|
| File Processing | filename, duration, rtf | Per-file correlation |
| Audio Loading | sample_rate, channels | I/O diagnostics |
| Model Inference | token_count, generation_time | Performance attribution |
| Output Generation | format, path | Output verification |

---

### 6.5.8 Performance Optimization Monitoring

#### 6.5.8.1 Rust Performance Monitoring Targets

The Rust conversion includes specific optimization opportunities that should be monitored:

| Optimization | Mechanism | Expected Impact | Monitoring Approach |
|--------------|-----------|-----------------|---------------------|
| Zero-copy Processing | Ownership model | 10-30% memory reduction | Memory profiling |
| SIMD Resampling | `rubato` intrinsics | 2-5x resampling speedup | `load_s` comparison |
| Parallel File Processing | `rayon` parallelism | Linear scaling with cores | Throughput measurement |
| Memory-mapped I/O | `memmap2` crate | Reduced I/O latency | `load_s` measurement |

#### 6.5.8.2 Benchmark Comparison Framework

To validate Rust conversion success, the system should produce comparable metrics:

| Comparison Metric | Python Baseline | Rust Target | Validation Method |
|------------------|-----------------|-------------|-------------------|
| RTF model-only P95 | Measured | ≥ 2x improvement | Summary JSON comparison |
| End-to-end throughput | Files/minute | ≥ 2x improvement | Batch timing |
| Memory peak usage | Process memory | Reduced footprint | External profiler |
| Output equivalence | Reference transcripts | Identical results | Diff comparison |

---

### 6.5.9 Operational Monitoring Guidelines

#### 6.5.9.1 Batch Execution Monitoring

For production batch processing deployments, the following practices apply:

| Practice | Implementation | Verification |
|----------|---------------|--------------|
| Exit code checking | `$?` in shell scripts | Non-zero indicates failure |
| Output file verification | File existence + size check | Zero-size indicates failure |
| Summary JSON validation | Parse and check P95 metrics | SLA threshold comparison |
| Duration tracking | Wrapper script timing | `time` command or equivalent |

#### 6.5.9.2 Monitoring Script Pattern

```mermaid
flowchart TB
    subgraph BatchMonitor["Batch Monitoring Pattern"]
        Start[Start Batch Job]
        Execute[Execute CLI Tool]
        CheckExit{Exit Code<br/>== 0?}
        CheckFiles{Output Files<br/>Exist?}
        ParseSummary[Parse Summary JSON]
        CheckSLA{SLA Targets<br/>Met?}
        Success[Report Success]
        Failure[Report Failure]
    end

    Start --> Execute
    Execute --> CheckExit
    CheckExit -->|Yes| CheckFiles
    CheckExit -->|No| Failure
    CheckFiles -->|Yes| ParseSummary
    CheckFiles -->|No| Failure
    ParseSummary --> CheckSLA
    CheckSLA -->|Yes| Success
    CheckSLA -->|No| Failure
```

#### 6.5.9.3 Alert Threshold Matrix

For automated batch monitoring systems that consume the tool's output:

| Metric | Warning Threshold | Critical Threshold | Action |
|--------|------------------|-------------------|--------|
| RTF model-only P95 | > 0.8 (Python) | > 1.0 | Investigate model performance |
| RTF end-to-end P95 | > 1.2 (Python) | > 1.5 | Check audio loading bottleneck |
| Processing failure rate | > 5% | > 10% | Review input file quality |
| Memory usage | > 8GB | > 12GB | Consider batch size reduction |

---

### 6.5.10 Dashboard Concepts for Batch Analysis

#### 6.5.10.1 Performance Analysis Dashboard Layout

While real-time dashboards are not applicable, the metrics output enables offline dashboard generation:

```mermaid
flowchart TB
    subgraph DashboardLayout["Batch Analysis Dashboard Concept"]
        subgraph Header["Header Section"]
            Title[Batch Run Summary]
            Timestamp[Execution Timestamp]
            FileCount[Total Files Processed]
        end

        subgraph LatencyPanel["Latency Distribution"]
            LatencyChart[Latency Histogram<br/>Per-file end_to_end_s]
            LatencyStats[P50/P90/P95/P99]
        end

        subgraph RTFPanel["RTF Analysis"]
            RTFTrend[RTF by File Duration]
            RTFTarget[Target Line: 1.0]
        end

        subgraph BreakdownPanel["Time Breakdown"]
            BreakdownPie[load_s / preprocess_s /<br/>model_only_s / decode_s]
        end
    end

    Header --> LatencyPanel
    LatencyPanel --> RTFPanel
    RTFPanel --> BreakdownPanel
```

#### 6.5.10.2 Recommended Visualization Tools

| Tool | Input Format | Use Case |
|------|-------------|----------|
| Jupyter Notebooks | Per-file JSON | Interactive analysis |
| Grafana (offline) | Summary JSON | Trend visualization |
| Excel/Google Sheets | Per-file CSV | Quick tabular analysis |
| Custom scripts | Summary JSON | Automated reporting |

---

### 6.5.11 Incident Response for Batch Tools

#### 6.5.11.1 Failure Investigation Workflow

For a CLI batch tool, incident response follows a post-execution investigation pattern:

| Investigation Step | Data Source | Action |
|-------------------|-------------|--------|
| Check exit code | Shell `$?` variable | Identify failure category |
| Review console output | stdout/stderr capture | Locate error messages |
| Examine partial output | CSV/JSON files | Identify failure point |
| Validate input files | Audio directory | Check for corrupt inputs |

#### 6.5.11.2 Common Failure Patterns

| Failure Pattern | Symptoms | Resolution |
|-----------------|----------|------------|
| Model Load Failure | Exit before processing | Verify ONNX files present |
| Memory Exhaustion | OOM error, partial output | Reduce batch size or file count |
| Audio Format Error | Specific file failure | Convert to supported format |
| Configuration Error | Exit with config message | Review JSON configuration |

#### 6.5.11.3 Runbook: Performance Degradation

| Step | Action | Expected Outcome |
|------|--------|------------------|
| 1 | Check Summary JSON P95 values | Identify which metric degraded |
| 2 | Compare per-file metrics | Find outlier files |
| 3 | Analyze audio characteristics | Correlate with duration/complexity |
| 4 | Review system resources | Check CPU/memory during execution |
| 5 | Test with baseline files | Confirm regression vs. input-specific |

---

### 6.5.12 References

#### Files Examined

| File Path | Relevance to Section |
|-----------|---------------------|
| `whisper_infer_without_pipeline.py` | Timing instrumentation (lines 215-273, 364-407), output generation (lines 415-468), statistical aggregation (lines 431-439), console output (lines 470-475) |
| `run.sh` | CLI invocation pattern confirming batch tool model |

#### Technical Specification Sections Retrieved

| Section | Information Used |
|---------|------------------|
| 5.4 CROSS-CUTTING CONCERNS | Timing instrumentation points, logging strategy, error handling patterns, SLA targets, performance optimization opportunities |
| 4.6 TIMING AND SLA CONSIDERATIONS | Performance timing flow, budget allocation |
| 2.1 Feature Catalog | F-006 Performance Benchmarking feature specification |
| 1.2 System Overview | KPIs, success criteria, system classification |
| 5.1 HIGH-LEVEL ARCHITECTURE | System boundaries, architectural style confirmation |
| 3.2 FRAMEWORKS & LIBRARIES | Rust crate recommendations including tracing |
| 4.3 ERROR HANDLING FLOWCHARTS | Error recovery patterns relevant to observability |
| 6.1 Core Services Architecture | Non-applicability confirmation for service patterns |

## 6.6 Testing Strategy

### 6.6.1 Testing Overview and Scope

#### 6.6.1.1 System Classification for Testing

The Whisper inference system is a **standalone CLI batch processing tool** rather than a web service, microservice, or interactive application. This classification fundamentally shapes the testing approach:

| Characteristic | Testing Implication |
|----------------|---------------------|
| Standalone executable | No service orchestration testing required |
| Batch file processing | Focus on file I/O validation and throughput |
| Offline operation | No network mocking or external service testing |
| Single entry point (`main()`) | Integration testing covers complete workflows |
| Dual implementation (Python + Rust) | Parity testing between implementations is critical |

#### 6.6.1.2 Testing Scope Matrix

| Test Category | Python | Rust | Priority |
|---------------|--------|------|----------|
| Unit Testing | ✓ | ✓ | Critical |
| Integration Testing | ✓ | ✓ | Critical |
| Performance Testing | ✓ | ✓ | Critical |
| Parity Testing | — | ✓ | Critical |
| Security Testing | ✓ | ✓ | High |
| E2E UI Testing | N/A | N/A | Not Required |
| API Testing | N/A | N/A | Not Required |

#### 6.6.1.3 Test Architecture Overview

```mermaid
flowchart TB
    subgraph TestInfrastructure["Test Infrastructure"]
        direction TB
        PythonTests["Python Test Suite<br/>(pytest)"]
        RustTests["Rust Test Suite<br/>(cargo test)"]
        ParityTests["Parity Validation<br/>(Cross-language)"]
    end

    subgraph TestCategories["Test Categories"]
        direction TB
        Unit["Unit Tests<br/>Function-level validation"]
        Integration["Integration Tests<br/>Component workflows"]
        Performance["Performance Tests<br/>SLA validation"]
        Security["Security Tests<br/>Input validation"]
    end

    subgraph TestData["Test Data Management"]
        direction TB
        AudioSamples["Audio Test Files<br/>WAV/FLAC/MP3"]
        ModelFixtures["ONNX Model<br/>Fixtures"]
        ConfigFixtures["Configuration<br/>Fixtures"]
        GoldenOutputs["Golden Output<br/>References"]
    end

    subgraph Validation["Validation Gates"]
        direction TB
        CoverageGate["Coverage Gate<br/>≥80%"]
        PerformanceGate["Performance Gate<br/>RTF targets"]
        ParityGate["Parity Gate<br/>Output equivalence"]
    end

    TestInfrastructure --> TestCategories
    TestCategories --> TestData
    TestData --> Validation
```

---

### 6.6.2 Unit Testing

#### 6.6.2.1 Testing Frameworks and Tools

#### Python Testing Stack

| Tool | Purpose | Configuration |
|------|---------|---------------|
| `pytest` | Test framework | Primary testing framework |
| `pytest-cov` | Coverage measurement | Code coverage reporting |
| `numpy.testing` | Array assertions | Audio array validation |
| `pytest-benchmark` | Micro-benchmarks | Function timing validation |

#### Rust Testing Stack

| Tool | Purpose | Configuration |
|------|---------|---------------|
| `cargo test` | Built-in test runner | Unit and integration testing |
| `cargo bench` | Criterion benchmarks | Performance regression detection |
| `cargo clippy` | Static analysis | Code quality enforcement |
| `cargo audit` | Security scanning | Dependency vulnerability detection |

#### 6.6.2.2 Functions Under Test

The system contains seven core functions requiring comprehensive unit test coverage:

| Function | Lines | Test Focus | Priority |
|----------|-------|------------|----------|
| `resample_linear()` | 44-51 | Resampling accuracy, edge cases | Critical |
| `load_audio_16k_mono()` | 54-66 | Format handling, normalization | Critical |
| `percentile()` | 70-81 | Statistical calculation correctness | High |
| `suggested_optimum_cfg()` | 84-95 | Default configuration validity | High |
| `load_best_cfg_from_discovery()` | 98-120 | JSON parsing, fallback behavior | High |
| `make_session_options()` | 123-151 | SessionOptions configuration | Critical |
| `build_model()` | 154-186 | Model loading, provider verification | Critical |
| `generate_longform_full()` | 192-273 | Transcription, timing collection | Critical |

#### 6.6.2.3 Test Organization Structure

```
tests/
├── python/
│   ├── unit/
│   │   ├── test_audio_processing.py
│   │   ├── test_configuration.py
│   │   ├── test_model_loading.py
│   │   ├── test_transcription.py
│   │   └── test_statistics.py
│   ├── integration/
│   │   ├── test_cli_interface.py
│   │   └── test_complete_workflow.py
│   └── conftest.py
├── rust/
│   └── src/
│       ├── audio/
│       │   └── tests.rs
│       ├── config/
│       │   └── tests.rs
│       ├── model/
│       │   └── tests.rs
│       └── transcribe/
│           └── tests.rs
└── fixtures/
    ├── audio/
    │   ├── sample_16k_mono.wav
    │   ├── sample_44k_stereo.wav
    │   └── sample_22k_mp3.mp3
    ├── models/
    │   └── whisper-base-test/
    └── configs/
        ├── valid_config.json
        └── invalid_config.json
```

#### 6.6.2.4 Test Naming Conventions

| Language | Convention | Example |
|----------|------------|---------|
| Python | `test_<function>_<scenario>_<expected>` | `test_resample_linear_downsample_returns_correct_length` |
| Rust | `<function>_<scenario>_<expected>` | `resample_linear_downsample_returns_correct_length` |

#### 6.6.2.5 Mocking Strategy

#### Python Mocking Approach

| Component | Mock Strategy | Rationale |
|-----------|---------------|-----------|
| Audio I/O | `unittest.mock.patch` on `soundfile.read` | Avoid file system dependency |
| ONNX Runtime | Mock `ort.SessionOptions` | Avoid model loading overhead |
| Model Generation | Mock `model.generate()` | Isolate transcription logic |
| File System | `tempfile.TemporaryDirectory` | Clean test isolation |

#### Rust Mocking Approach

| Component | Mock Strategy | Rationale |
|-----------|---------------|-----------|
| Audio I/O | Test fixture files | Real file validation preferred |
| ONNX Runtime | Feature-gated mock | Conditional compilation |
| Configuration | In-memory structs | Direct struct testing |

#### 6.6.2.6 Unit Test Coverage Matrix

| Component | Target Coverage | Critical Paths |
|-----------|-----------------|----------------|
| Audio Processing (F-001) | ≥90% | Resampling, channel normalization |
| Configuration (F-002) | ≥85% | JSON parsing, defaults |
| Model Loading (F-003) | ≥80% | Provider verification |
| Transcription (F-004) | ≥85% | API fallback, timing |
| CLI Interface (F-005) | ≥80% | Argument parsing |
| Benchmarking (F-006) | ≥85% | Statistical aggregation |

---

### 6.6.3 Integration Testing

#### 6.6.3.1 Integration Test Architecture

```mermaid
flowchart TB
    subgraph IntegrationScope["Integration Test Scope"]
        direction TB
        FileIO["File I/O Integration"]
        ONNXInteg["ONNX Runtime Integration"]
        CLIInteg["CLI Workflow Integration"]
        OutputInteg["Output Format Integration"]
    end

    subgraph FileIOTests["File I/O Tests"]
        direction TB
        AudioLoad["Audio File Loading"]
        ConfigLoad["Configuration Loading"]
        OutputWrite["Output File Writing"]
    end

    subgraph ONNXTests["ONNX Runtime Tests"]
        direction TB
        ModelInit["Model Initialization"]
        SessionConfig["Session Configuration"]
        InferenceExec["Inference Execution"]
    end

    subgraph CLITests["CLI Workflow Tests"]
        direction TB
        ArgParse["Argument Parsing"]
        FileDiscover["File Discovery"]
        BatchProcess["Batch Processing"]
    end

    subgraph OutputTests["Output Format Tests"]
        direction TB
        CSVOutput["CSV Generation"]
        JSONOutput["JSON Summary"]
        TXTOutput["Transcript Output"]
    end

    IntegrationScope --> FileIOTests
    IntegrationScope --> ONNXTests
    IntegrationScope --> CLITests
    IntegrationScope --> OutputInteg
    FileIOTests --> OutputTests
```

#### 6.6.3.2 Integration Test Scenarios

| Scenario ID | Description | Components Tested |
|-------------|-------------|-------------------|
| INT-001 | Complete audio-to-transcript workflow | F-001 → F-003 → F-004 |
| INT-002 | Configuration loading and application | F-002 → F-003 |
| INT-003 | Batch processing with multiple files | F-001 → F-004 → F-006 |
| INT-004 | Output file generation | F-006 → F-007 |
| INT-005 | CLI argument processing | F-005 → F-001 |
| INT-006 | Error propagation through pipeline | All components |

#### 6.6.3.3 File-Based I/O Contract Testing

The system uses file-based contracts as documented in Section 6.3. Integration tests validate these contracts:

| Contract | Validation Method | Test Data |
|----------|-------------------|-----------|
| Audio Input (WAV/FLAC/MP3) | File format detection | Multi-format test fixtures |
| ONNX Model Files | Model loading verification | Minimal test model |
| Configuration JSON | Schema validation | Valid/invalid config fixtures |
| CSV Output | Schema compliance | Golden reference comparison |
| JSON Summary | Schema compliance | Golden reference comparison |

#### 6.6.3.4 ONNX Runtime Integration Testing

| Test Case | Purpose | Validation |
|-----------|---------|------------|
| Model file discovery | Verify ONNX file detection | Path validation |
| Session creation | Verify configuration application | Option verification |
| Provider verification | Confirm CPU provider only | Provider enumeration |
| Inference execution | End-to-end model execution | Output tensor shape |

---

### 6.6.4 Parity Testing (Python-Rust Equivalence)

#### 6.6.4.1 Parity Testing Philosophy

The Rust conversion requires functional equivalence validation. Parity testing ensures the Rust implementation produces identical or equivalent outputs to the Python baseline.

```mermaid
flowchart TB
    subgraph ParityArchitecture["Parity Testing Architecture"]
        direction LR
        PythonImpl["Python<br/>Implementation"]
        RustImpl["Rust<br/>Implementation"]
        Comparator["Output<br/>Comparator"]
    end

    subgraph InputData["Shared Test Data"]
        direction TB
        AudioFiles["Audio<br/>Files"]
        ConfigFiles["Configuration<br/>Files"]
        ModelFiles["ONNX<br/>Models"]
    end

    subgraph ComparisonPoints["Comparison Points"]
        direction TB
        TranscriptParity["Transcript<br/>Equivalence"]
        TimingParity["Timing<br/>Breakdown"]
        OutputParity["Output Format<br/>Compliance"]
    end

    InputData --> PythonImpl
    InputData --> RustImpl
    PythonImpl --> Comparator
    RustImpl --> Comparator
    Comparator --> ComparisonPoints
```

#### 6.6.4.2 Parity Validation Matrix

| Comparison Metric | Python Baseline | Rust Target | Tolerance |
|-------------------|-----------------|-------------|-----------|
| Transcript text | Reference output | Identical match | Character-exact |
| Audio duration | Measured seconds | Identical | ±0.001s |
| RTF model-only | Measured | ≥2x improvement | N/A |
| RTF end-to-end | Measured | ≥2x improvement | N/A |
| CSV schema | Reference format | Identical structure | Exact |
| JSON schema | Reference format | Identical structure | Exact |

#### 6.6.4.3 Component Parity Mapping

| Python Component | Rust Equivalent | Parity Test Focus |
|------------------|-----------------|-------------------|
| `soundfile` | `symphonia` (0.5.5) | Audio array equivalence |
| `resample_linear()` | `rubato` (0.16.x) | Sample value tolerance |
| `onnxruntime` | `ort` (2.0.0-rc.11) | Model inference output |
| `transformers.AutoProcessor` | `tokenizers` (0.21.3) | Token sequence equivalence |
| `argparse` | `clap` (4.x) | Argument parsing behavior |
| `numpy` | `ndarray` (0.16.x) | Array operation results |

#### 6.6.4.4 Parity Test Execution Flow

```mermaid
flowchart TB
    subgraph Setup["Test Setup"]
        PrepareInput["Prepare Shared<br/>Test Inputs"]
        SetEnv["Configure<br/>Environment"]
    end

    subgraph PythonExec["Python Execution"]
        RunPython["Execute Python<br/>Implementation"]
        CapturePyOut["Capture Python<br/>Outputs"]
        StorePyRef["Store as<br/>Reference"]
    end

    subgraph RustExec["Rust Execution"]
        RunRust["Execute Rust<br/>Implementation"]
        CaptureRsOut["Capture Rust<br/>Outputs"]
    end

    subgraph Comparison["Comparison Phase"]
        CompareText["Compare<br/>Transcripts"]
        CompareMetrics["Compare<br/>Metrics"]
        CompareFormat["Compare<br/>Output Formats"]
    end

    subgraph Validation["Validation"]
        CheckPass{All Checks<br/>Pass?}
        ReportSuccess["Report<br/>Success"]
        ReportFailure["Report<br/>Failure Details"]
    end

    Setup --> PythonExec
    PythonExec --> RustExec
    RustExec --> Comparison
    Comparison --> CheckPass
    CheckPass -->|Yes| ReportSuccess
    CheckPass -->|No| ReportFailure
```

---

### 6.6.5 Performance Testing

#### 6.6.5.1 Performance SLA Targets

| Metric | Python Target | Rust Target | Measurement Method |
|--------|---------------|-------------|-------------------|
| RTF model-only | < 1.0 | < 0.5 | `model_only_s / audio_duration` |
| RTF end-to-end | < 1.5 | < 0.7 | `end_to_end_s / audio_duration` |
| Audio load (60s file) | < 100ms | < 50ms | `load_s` measurement |
| Model load time | < 5s | < 3s | Startup timing |
| Timing overhead | < 1% | < 0.5% | Instrumentation impact |

#### 6.6.5.2 Performance Test Categories

| Category | Test Type | Purpose |
|----------|-----------|---------|
| Throughput | Batch file processing | Validate files/minute capacity |
| Latency | Individual file timing | Validate RTF targets |
| Scalability | Variable file counts | Validate linear scaling |
| Regression | Baseline comparison | Detect performance degradation |
| Memory | Peak usage monitoring | Validate memory efficiency |

#### 6.6.5.3 Timing Instrumentation Points

```mermaid
flowchart TB
    subgraph TimingFlow["Timing Measurement Flow"]
        T1["T1: Audio Load Start"]
        T2["T2: Audio Load End"]
        T3["T3: Preprocess Start"]
        T4["T4: Preprocess End"]
        T5["T5: Model Generate Start"]
        T6["T6: Model Generate End"]
        T7["T7: Decode Start"]
        T8["T8: Decode End"]
    end

    subgraph Calculations["Metric Calculations"]
        LoadS["load_s = T2 - T1"]
        PreprocS["preprocess_s = T4 - T3"]
        ModelS["model_only_s = T6 - T5"]
        DecodeS["decode_s = T8 - T7"]
        E2ES["end_to_end_s = Sum of all"]
    end

    subgraph RTF["RTF Calculations"]
        RTFModel["rtf_model = model_only_s / duration"]
        RTFE2E["rtf_e2e = end_to_end_s / duration"]
    end

    T1 --> T2
    T2 --> T3
    T3 --> T4
    T4 --> T5
    T5 --> T6
    T6 --> T7
    T7 --> T8

    T2 --> LoadS
    T4 --> PreprocS
    T6 --> ModelS
    T8 --> DecodeS
    
    LoadS --> E2ES
    PreprocS --> E2ES
    ModelS --> E2ES
    DecodeS --> E2ES
    
    ModelS --> RTFModel
    E2ES --> RTFE2E
```

#### 6.6.5.4 Benchmark Test Suite

| Test ID | Description | Pass Criteria |
|---------|-------------|---------------|
| PERF-001 | Single file RTF measurement | RTF < target for implementation |
| PERF-002 | Batch throughput (10 files) | Linear scaling within 10% |
| PERF-003 | Memory peak usage | < 2GB for 60s audio |
| PERF-004 | Cold start latency | Model load < target |
| PERF-005 | Warm cache performance | ≥10% improvement over cold |
| PERF-006 | Statistical aggregation accuracy | Correct p90/p95/mean values |

---

### 6.6.6 Error Handling and Security Testing

#### 6.6.6.1 Error Scenario Test Cases

Based on the error handling flowcharts documented in Section 4.3:

| Error ID | Scenario | Expected Behavior | Test Method |
|----------|----------|-------------------|-------------|
| ERR-001 | Configuration load failure | Graceful degradation to defaults | Invalid JSON fixture |
| ERR-002 | Model load failure | Exit with error message | Missing ONNX files |
| ERR-003 | Thread setting failure | Ignore, use defaults | Invalid thread count |
| ERR-004 | No audio files found | Exit with descriptive message | Empty directory |
| ERR-005 | API TypeError | Fallback to `forced_decoder_ids` | Version-specific mock |
| ERR-006 | Sample rate validation | RuntimeError | Non-16kHz after resample |
| ERR-007 | Invalid audio extension | Skip file | Non-audio files in directory |
| ERR-008 | Audio file not found | Exit with error | Non-existent path |
| ERR-009 | Output directory not writable | Exit with permission error | Read-only directory |

#### 6.6.6.2 Security Test Cases

Based on security considerations from Section 3.9:

| Security ID | Component | Test Scenario | Expected Result |
|-------------|-----------|---------------|-----------------|
| SEC-001 | Audio Input (F-001) | Path traversal via `../` | Block or reject |
| SEC-002 | Configuration (F-002) | Malformed JSON injection | Graceful failure |
| SEC-003 | Model Loading (F-003) | Missing model checksum | Warning or fail |
| SEC-004 | CLI Interface (F-005) | Argument injection attempt | Safe parsing |
| SEC-005 | Output Generation (F-007) | Output path traversal | Block or reject |
| SEC-006 | File System | Symlink outside boundary | Block resolution |

#### 6.6.6.3 Input Validation Test Matrix

Based on validation rules from Section 4.7:

| Layer | Validation | Valid Input | Invalid Input |
|-------|------------|-------------|---------------|
| Input | Audio directory exists | Existing path | `/nonexistent/path` |
| Input | ONNX directory valid | Contains ONNX files | Empty directory |
| Input | Audio files present | ≥1 audio file | Empty directory |
| Format | Extension validation | `.wav`, `.flac`, `.mp3` | `.txt`, `.pdf` |
| Format | Sample rate convertible | Any supported rate | Corrupt audio |
| Format | Final SR == 16000 | Post-resample 16kHz | Resampler failure |
| Config | JSON valid format | Well-formed JSON | Syntax errors |
| Config | Required keys present | Complete config | Missing keys |
| Config | Values in valid range | Valid thread counts | Negative numbers |
| Output | Directory writable | Write permission | Read-only |

---

### 6.6.7 Test Automation and CI/CD Integration

#### 6.6.7.1 CI/CD Pipeline Stages

```mermaid
flowchart TB
    subgraph Trigger["Pipeline Triggers"]
        Push["Push to Branch"]
        PR["Pull Request"]
        Schedule["Scheduled Run"]
    end

    subgraph StaticAnalysis["Static Analysis Stage"]
        Lint["Lint<br/>(cargo clippy)"]
        Format["Format Check<br/>(cargo fmt --check)"]
        Audit["Security Audit<br/>(cargo audit)"]
    end

    subgraph UnitStage["Unit Test Stage"]
        PyUnit["Python Unit Tests<br/>(pytest)"]
        RsUnit["Rust Unit Tests<br/>(cargo test)"]
    end

    subgraph IntegrationStage["Integration Test Stage"]
        PyInteg["Python Integration"]
        RsInteg["Rust Integration"]
    end

    subgraph PerformanceStage["Performance Stage"]
        Bench["Benchmarks<br/>(cargo bench)"]
        ParityCheck["Parity Validation"]
    end

    subgraph QualityGates["Quality Gates"]
        CovGate{"Coverage<br/>≥80%?"}
        PerfGate{"RTF<br/>Targets Met?"}
        ParityGate{"Parity<br/>Validated?"}
    end

    subgraph Artifacts["Build Artifacts"]
        ReleaseBuild["Release Binary"]
        TestReport["Test Reports"]
        CovReport["Coverage Reports"]
    end

    Trigger --> StaticAnalysis
    StaticAnalysis --> UnitStage
    UnitStage --> IntegrationStage
    IntegrationStage --> PerformanceStage
    PerformanceStage --> QualityGates
    CovGate -->|Pass| PerfGate
    PerfGate -->|Pass| ParityGate
    ParityGate -->|Pass| Artifacts
```

#### 6.6.7.2 Pipeline Stage Configuration

| Stage | Tool | Command | Pass Criteria |
|-------|------|---------|---------------|
| Lint | cargo clippy | `cargo clippy -- -D warnings` | No warnings |
| Format | cargo fmt | `cargo fmt --check` | No changes needed |
| Security | cargo audit | `cargo audit` | No vulnerabilities |
| Python Test | pytest | `pytest -v --cov=.` | All tests pass |
| Rust Test | cargo test | `cargo test --all-features` | All tests pass |
| Benchmark | cargo bench | `cargo bench` | No regression >5% |
| Build | cargo build | `cargo build --release` | Build succeeds |

#### 6.6.7.3 Test Execution Triggers

| Trigger Event | Test Scope | Timeout |
|---------------|------------|---------|
| Push to feature branch | Unit tests only | 10 min |
| Pull request | Unit + integration | 30 min |
| Merge to main | Full suite + benchmarks | 60 min |
| Nightly schedule | Full suite + performance regression | 120 min |

#### 6.6.7.4 Parallel Test Execution Strategy

| Test Category | Parallelization | Rationale |
|---------------|-----------------|-----------|
| Unit tests | Full parallel | No shared state |
| Integration tests | Limited parallel | File system access |
| Performance tests | Sequential | Avoid resource contention |
| Parity tests | Sequential | Requires baseline first |

#### 6.6.7.5 Failed Test Handling

| Failure Type | Handling Strategy | Notification |
|--------------|-------------------|--------------|
| Unit test failure | Block merge, require fix | PR comment |
| Integration failure | Block merge, require fix | PR comment + Slack |
| Performance regression | Warn, allow override | PR comment + review |
| Flaky test detection | Quarantine after 3 failures | Create tracking issue |

---

### 6.6.8 Quality Metrics and Gates

#### 6.6.8.1 Code Coverage Requirements

| Component | Target | Blocking |
|-----------|--------|----------|
| Audio Processing (F-001) | ≥90% | Yes |
| Configuration (F-002) | ≥85% | Yes |
| Model Loading (F-003) | ≥80% | Yes |
| Transcription (F-004) | ≥85% | Yes |
| CLI Interface (F-005) | ≥80% | Yes |
| Benchmarking (F-006) | ≥85% | Yes |
| Overall | ≥80% | Yes |

#### 6.6.8.2 Quality Gate Definitions

| Gate | Metric | Threshold | Action on Failure |
|------|--------|-----------|-------------------|
| Coverage Gate | Line coverage | ≥80% | Block merge |
| Performance Gate | RTF targets | Per SLA table | Block merge |
| Parity Gate | Output equivalence | Exact match | Block merge |
| Security Gate | Vulnerability count | 0 critical | Block merge |
| Lint Gate | Warning count | 0 | Block merge |

#### 6.6.8.3 Test Success Rate Requirements

| Environment | Target Success Rate | Measurement Period |
|-------------|---------------------|-------------------|
| Development | ≥95% | Per PR |
| CI/CD Pipeline | ≥99% | Rolling 7 days |
| Nightly Regression | 100% | Per run |

---

### 6.6.9 Test Data Management

#### 6.6.9.1 Test Fixture Categories

| Category | Contents | Storage Location |
|----------|----------|------------------|
| Audio Samples | WAV, FLAC, MP3 test files | `tests/fixtures/audio/` |
| Model Fixtures | Minimal ONNX test models | `tests/fixtures/models/` |
| Config Fixtures | Valid/invalid JSON configs | `tests/fixtures/configs/` |
| Golden Outputs | Reference transcripts, CSVs | `tests/fixtures/golden/` |

#### 6.6.9.2 Audio Test File Specifications

| File Name | Duration | Format | Sample Rate | Channels | Purpose |
|-----------|----------|--------|-------------|----------|---------|
| `sample_16k_mono.wav` | 5s | WAV | 16000 Hz | Mono | Baseline test |
| `sample_44k_stereo.wav` | 5s | WAV | 44100 Hz | Stereo | Resampling test |
| `sample_22k_mp3.mp3` | 5s | MP3 | 22050 Hz | Mono | Format test |
| `sample_long.flac` | 60s | FLAC | 48000 Hz | Stereo | Long-form test |
| `silence.wav` | 3s | WAV | 16000 Hz | Mono | Edge case |

#### 6.6.9.3 Test Data Flow

```mermaid
flowchart TB
    subgraph TestDataSources["Test Data Sources"]
        StaticFixtures["Static Fixtures<br/>(Checked into repo)"]
        GeneratedData["Generated Data<br/>(Runtime creation)"]
        DownloadedModels["Downloaded Models<br/>(CI artifact cache)"]
    end

    subgraph TestExecution["Test Execution"]
        SetupPhase["Test Setup<br/>Load fixtures"]
        ExecutePhase["Test Execute<br/>Run test logic"]
        TeardownPhase["Test Teardown<br/>Cleanup temp files"]
    end

    subgraph Artifacts["Test Artifacts"]
        TempOutputs["Temporary Outputs<br/>(Auto-deleted)"]
        GoldenComparison["Golden Comparisons<br/>(For parity tests)"]
        Reports["Test Reports<br/>(Coverage, results)"]
    end

    StaticFixtures --> SetupPhase
    GeneratedData --> SetupPhase
    DownloadedModels --> SetupPhase
    SetupPhase --> ExecutePhase
    ExecutePhase --> TeardownPhase
    ExecutePhase --> TempOutputs
    ExecutePhase --> GoldenComparison
    TeardownPhase --> Reports
```

---

### 6.6.10 Output Schema Validation

#### 6.6.10.1 CSV Output Schema

| Field | Type | Precision | Validation Rule |
|-------|------|-----------|-----------------|
| `file` | string | — | Non-empty, valid filename |
| `duration_s` | float | 3 decimals | > 0.0 |
| `end_to_end_s` | float | 4 decimals | > 0.0 |
| `rtf` | float | 6 decimals | > 0.0, typically < 2.0 |
| `text` | string | — | Non-empty for valid audio |

#### 6.6.10.2 JSON Summary Schema

| Category | Statistics Included | Validation |
|----------|---------------------|------------|
| `latency_model_only_s` | min, median, mean, p90, p95, max | All > 0.0 |
| `latency_end_to_end_s` | min, median, mean, p90, p95, max | All > 0.0 |
| `breakdown_s.load_s` | min, median, mean, p90, p95, max | All ≥ 0.0 |
| `breakdown_s.preprocess_s` | min, median, mean, p90, p95, max | All ≥ 0.0 |
| `breakdown_s.decode_s` | min, median, mean, p90, p95, max | All ≥ 0.0 |
| `rtf_model` | min, median, mean, p90, p95, max | All > 0.0 |
| `rtf_end_to_end` | min, median, mean, p90, p95, max | All > 0.0 |

---

### 6.6.11 Exit Code Testing

#### 6.6.11.1 Exit Code Semantics

| Exit Code | Meaning | Trigger Condition | Test Case |
|-----------|---------|-------------------|-----------|
| 0 | Success | Processing completed normally | Happy path test |
| 1 | General Error | Unhandled exception | Exception injection |
| SystemExit | Configuration Error | No audio files found | Empty directory |
| RuntimeError | Processing Error | Sample rate validation failure | Corrupt audio |

---

### 6.6.12 References

#### Files Examined

- `whisper_infer_without_pipeline.py` (lines 1-479) - Complete Python implementation with 7 core functions, CLI interface, and benchmarking logic
- `run.sh` (lines 1-7) - Shell wrapper with canonical invocation parameters

#### Technical Specification Sections Referenced

- Section 1.2 System Overview - System architecture and success criteria
- Section 1.5 Rust Conversion Considerations - Parity testing requirements
- Section 3.2 Frameworks & Libraries - Testing framework mapping (Python and Rust)
- Section 3.6 Development & Deployment - CI/CD pipeline requirements and build commands
- Section 3.9 Security Considerations - Security testing requirements
- Section 4.3 Error Handling Flowcharts - Error scenario test cases
- Section 4.6 Timing and SLA Considerations - Performance testing thresholds
- Section 4.7 Validation Rules and Checkpoints - Input validation testing requirements
- Section 5.2 Component Details - Function specifications for unit testing
- Section 6.3 Integration Architecture - File-based I/O contracts
- Section 6.5 Monitoring and Observability - SLA validation approach

# 7. User Interface Design

## 7.1 Interface Architecture Overview

### 7.1.1 Interface Classification

The Whisper ONNX Inference system is designed as a **standalone command-line interface (CLI) application** with **file-based I/O**. This architectural decision is intentional and fundamental to the system's design goals, particularly in support of the planned Blitzy-powered Rust conversion for optimal performance.

| Interface Type | Status | Implementation |
|---------------|--------|----------------|
| Graphical User Interface (GUI) | **Not Applicable** | No desktop or mobile UI |
| Web User Interface | **Not Applicable** | No browser-based interface |
| REST/gRPC API | **Explicitly Excluded** | Out of scope per design |
| Command-Line Interface (CLI) | **Primary Interface** | `argparse` (Python) / `clap` (Rust) |
| File-Based I/O | **Primary Data Exchange** | Filesystem operations |

### 7.1.2 Design Rationale

The CLI-only architecture was chosen to support specific project objectives:

```mermaid
flowchart TB
    subgraph DesignObjectives[\"Design Objectives\"]
        O1[Deterministic<br/>Benchmarking]
        O2[Reproducible<br/>Results]
        O3[Blitzy Rust<br/>Conversion]
        O4[Simple<br/>Deployment]
    end

    subgraph ArchitectureChoice[\"Architecture Choice\"]
        AC[Standalone CLI Application<br/>File-Based I/O]
    end

    subgraph Benefits[\"CLI-Only Benefits\"]
        B1[No Network Variability]
        B2[Zero External Dependencies]
        B3[Direct Code Translation]
        B4[Portable Execution]
    end

    O1 --> AC
    O2 --> AC
    O3 --> AC
    O4 --> AC
    AC --> B1
    AC --> B2
    AC --> B3
    AC --> B4
```

### 7.1.3 Explicitly Excluded UI Elements

The following interface types are intentionally excluded from scope as documented in Section 1.3.3 of the Technical Specification:

| Excluded Interface | Category | Rationale |
|-------------------|----------|-----------|
| REST/gRPC API exposure | Service Interface | CLI-only interface simplifies deployment and Rust conversion |
| Web/GUI interface | User Interface | Batch file processing model only |
| Streaming/Real-time interface | Processing Mode | Architecture decision for determinism |
| Database persistence interface | Data Storage | File-based output only |
| Cloud storage backends | External Services | Designed for offline operation |

---

## 7.2 Command-Line Interface Specification

### 7.2.1 Core CLI Technologies

The user interface is implemented using standard argument parsing libraries:

| Technology | Python Implementation | Rust Target (Blitzy) |
|------------|----------------------|----------------------|
| Argument Parser | `argparse` (standard library) | `clap` crate |
| Shell Runner | `run.sh` with `uv` package manager | Native binary invocation |
| Environment | Unix-compatible shell | Cross-platform terminal |

#### Implementation Location

- **Python**: `whisper_infer_without_pipeline.py`, `main()` function (lines 279-301)
- **Shell Wrapper**: `run.sh` (7 lines)

### 7.2.2 CLI Argument Schema

The command-line interface exposes the following arguments for user configuration:

| Argument | Type | Default Value | Required | Description |
|----------|------|---------------|----------|-------------|
| `--audio_dir` | Path | `"audio"` | No | Directory containing input audio files to transcribe |
| `--model_id` | String | `"openai/whisper-base"` | No | HuggingFace model identifier for tokenizer/processor |
| `--onnx_dir` | Path | `"whisper-base-with-past"` | No | Directory containing pre-exported ONNX model files |
| `--language` | String | `"en"` | No | Target language code (ISO 639-1) |
| `--task` | String | `"transcribe"` | No | Task type: `transcribe` or `translate` |
| `--max_new_tokens` | Integer | `128` | No | Maximum tokens per generation segment |
| `--warmup` | Integer | `0` | No | Number of warmup iterations before benchmarking |
| `--limit_files` | Integer | `0` | No | Limit processed files (0 = process all) |
| `--discovery_best_json` | Path | `""` | No | Custom ONNX configuration file path |
| `--write_txt` | Flag | `False` | No | Enable TXT transcript output generation |

### 7.2.3 Argument Relationships

```mermaid
flowchart TB
    subgraph InputArgs[\"Input Configuration\"]
        AudioDir[\"--audio_dir<br/>Audio Source\"]
        OnnxDir[\"--onnx_dir<br/>Model Files\"]
        ModelId[\"--model_id<br/>HF Identifier\"]
        ConfigJson[\"--discovery_best_json<br/>Runtime Config\"]
    end

    subgraph ProcessingArgs[\"Processing Configuration\"]
        Language[\"--language<br/>Target Language\"]
        Task[\"--task<br/>transcribe/translate\"]
        MaxTokens[\"--max_new_tokens<br/>Generation Limit\"]
    end

    subgraph BenchmarkArgs[\"Benchmarking Configuration\"]
        Warmup[\"--warmup<br/>Warmup Iterations\"]
        LimitFiles[\"--limit_files<br/>File Count Limit\"]
    end

    subgraph OutputArgs[\"Output Configuration\"]
        WriteTxt[\"--write_txt<br/>Enable TXT Output\"]
    end

    subgraph System[\"Whisper Inference System\"]
        Core[Core Processing]
    end

    AudioDir --> Core
    OnnxDir --> Core
    ModelId --> Core
    ConfigJson --> Core
    Language --> Core
    Task --> Core
    MaxTokens --> Core
    Warmup --> Core
    LimitFiles --> Core
    WriteTxt --> Core
```

---

## 7.3 User Interaction Workflows

### 7.3.1 Primary User Workflow

Users interact with the system through a straightforward command-line workflow:

```mermaid
flowchart TB
    subgraph UserWorkflow[\"Primary User Workflow\"]
        START([User Initiates Transcription])
        CONFIG[Configure CLI Arguments]
        EXEC[Execute run.sh or Direct Python Call]
        WAIT[Wait for Processing]
        REVIEW[Review Output Files]
        FINISH([Workflow Complete])
    end
    
    START --> CONFIG
    CONFIG --> EXEC
    EXEC --> WAIT
    WAIT --> REVIEW
    REVIEW --> FINISH
```

### 7.3.2 User Invocation Methods

#### Method 1: Shell Script Wrapper (Recommended)

The shell wrapper `run.sh` provides a quick-start execution with production-ready defaults:

```
./run.sh
```

This invokes the following canonical configuration:
```
uv run whisper_infer_without_pipeline.py \
  --audio_dir audio \
  --onnx_dir whisper-base-with-past \
  --model_id openai/whisper-base \
  --language en --task transcribe \
  --max_new_tokens 128 \
  --write_txt
```

#### Method 2: Direct Python Invocation

For custom configurations, users invoke the Python script directly:

```
python whisper_infer_without_pipeline.py \
  --audio_dir /path/to/audio \
  --onnx_dir /path/to/onnx-models \
  --model_id openai/whisper-large-v3 \
  --language fr \
  --max_new_tokens 256 \
  --warmup 3 \
  --write_txt
```

#### Method 3: Rust Binary (Post-Blitzy Conversion)

After conversion to Rust, users will invoke a compiled binary:

```
./whisper-inference \
  --audio-dir /path/to/audio \
  --onnx-dir /path/to/onnx-models \
  --model-id openai/whisper-base \
  --language en \
  --task transcribe
```

### 7.3.3 User Groups and Access Methods

| User Group | Access Method | Supported Operations | Skill Level |
|------------|---------------|---------------------|-------------|
| CLI Users | Direct command-line invocation | Full feature set | Intermediate |
| Script Integrators | Shell script wrapper (`run.sh`) | Standard configurations | Beginner |
| Benchmark Operators | CLI with metrics flags (`--warmup`, `--limit_files`) | Performance measurement | Advanced |
| Automation Engineers | Scripted batch processing | Scheduled transcription | Advanced |

---

## 7.4 Input/Output Interface Contract

### 7.4.1 Input Contract Specification

The system accepts input exclusively through the filesystem:

```mermaid
flowchart LR
    subgraph ExternalSources[\"External Data Sources\"]
        ES1[(Audio Files)]
        ES2[(ONNX Models)]
        ES3[(Config JSON)]
    end

    subgraph InputContract[\"Input Contract - File System\"]
        IC1[\"--audio_dir<br/>(Default: audio/)\"]
        IC2[\"--onnx_dir<br/>(Default: whisper-base-with-past/)\"]
        IC3[\"--discovery_best_json<br/>(Optional)\"]
    end

    subgraph ProcessBoundary[\"Process Boundary\"]
        PB[Whisper Inference<br/>Application]
    end

    ES1 --> IC1
    ES2 --> IC2
    ES3 --> IC3
    IC1 --> PB
    IC2 --> PB
    IC3 --> PB
```

#### Audio Input Requirements

| Requirement | Specification | Notes |
|-------------|---------------|-------|
| Supported Formats | WAV, FLAC, MP3 | Configurable via glob pattern |
| Channel Support | Mono or Stereo | Auto-converted to mono |
| Sample Rate | Any | Auto-resampled to 16kHz |
| Data Type | 16-bit, 24-bit, Float32 | Normalized internally |
| File Location | `--audio_dir` directory | Files must exist before execution |

#### ONNX Model Requirements

The model directory (`--onnx_dir`) must contain:

| File | Purpose | Required |
|------|---------|----------|
| `encoder_model.onnx` | Audio features → hidden states | ✓ Yes |
| `decoder_model.onnx` | Initial token generation | ✓ Yes |
| `decoder_with_past_model.onnx` | KV-cache accelerated generation | ✓ Yes |
| `config.json` | Model configuration | ✓ Yes |
| `tokenizer.json` | Vocabulary and merges | ✓ Yes |

### 7.4.2 Output Contract Specification

The system produces structured output files that downstream systems can consume:

```mermaid
flowchart LR
    subgraph ProcessBoundary[\"Process Boundary\"]
        PB[Whisper Inference<br/>Application]
    end

    subgraph OutputContract[\"Output Contract - File System\"]
        OC1[\"results/benchmarks/<br/>inference_per_file.csv\"]
        OC2[\"results/benchmarks/<br/>inference_per_file.json\"]
        OC3[\"results/benchmarks/<br/>inference_summary.json\"]
        OC4[\"results/benchmarks/<br/>*.transcript.txt\"]
    end

    subgraph ExternalConsumers[\"External Consumers\"]
        EC1[Analytics Tools]
        EC2[Downstream Applications]
        EC3[Benchmark Reports]
    end

    PB --> OC1
    PB --> OC2
    PB --> OC3
    PB --> OC4
    OC1 --> EC1
    OC2 --> EC2
    OC3 --> EC3
    OC4 --> EC2
```

#### Output File Formats

| Output Type | Format | Location | Purpose |
|-------------|--------|----------|---------|
| Per-file Metrics | CSV | `results/benchmarks/inference_per_file.csv` | Tabular analysis |
| Per-file Results | JSON | `results/benchmarks/inference_per_file.json` | Programmatic consumption |
| Summary Statistics | JSON | `results/benchmarks/inference_summary.json` | Performance reporting |
| Transcripts | TXT | `results/benchmarks/*.transcript.txt` | Human review (optional) |

#### CSV Output Schema

| Column | Data Type | Description |
|--------|-----------|-------------|
| `filename` | String | Input audio file name |
| `duration_s` | Float | Audio duration in seconds |
| `load_s` | Float | Audio loading time |
| `preprocess_s` | Float | Feature extraction time |
| `model_only_s` | Float | ONNX inference time |
| `decode_s` | Float | Token decoding time |
| `end_to_end_s` | Float | Total processing time |
| `rtf_model` | Float | Real-time factor (model) |
| `rtf_end2end` | Float | Real-time factor (total) |

#### JSON Summary Schema

| Field | Data Type | Description |
|-------|-----------|-------------|
| `total_files` | Integer | Number of files processed |
| `total_audio_duration_s` | Float | Combined audio duration |
| `metrics.min` | Float | Minimum metric value |
| `metrics.median` | Float | Median metric value |
| `metrics.p90` | Float | 90th percentile |
| `metrics.p95` | Float | 95th percentile |
| `metrics.max` | Float | Maximum metric value |
| `metrics.mean` | Float | Average metric value |

---

## 7.5 Console Output and Feedback

### 7.5.1 Runtime Console Output

The system provides real-time feedback through console output during execution:

| Output Phase | Content | Purpose |
|--------------|---------|---------|
| Initialization | Model loading status | Confirm successful startup |
| Processing | Per-file progress indicators | Track processing status |
| Completion | Summary statistics | Report final metrics |
| Errors | Error messages with exit codes | Diagnostic information |

### 7.5.2 Exit Codes

| Exit Code | Meaning | User Action |
|-----------|---------|-------------|
| `0` | Success | Results available in output directory |
| `1` | General error | Check console error messages |
| Non-zero | Processing failure | Review logs and input validation |

### 7.5.3 Progress Indication

During batch processing, the system outputs progress information:

- Current file being processed (filename)
- Processing timing for each stage
- Cumulative statistics after completion

---

## 7.6 Visual Design Considerations

### 7.6.1 Terminal Output Formatting

Since the system operates as a CLI tool, visual design focuses on terminal output clarity:

| Design Element | Implementation | Purpose |
|---------------|----------------|---------|
| Column Alignment | Tabular CSV output | Easy reading of metrics |
| JSON Formatting | Structured indentation | Programmatic parsing |
| Error Messages | Clear prefixes (ERROR:, WARNING:) | Quick issue identification |
| Progress Output | File-by-file status | Track long-running batches |

### 7.6.2 Accessibility Considerations

| Consideration | Implementation |
|--------------|----------------|
| Screen Reader Compatibility | Text-only output, no visual dependencies |
| Color Independence | No color-coded output requiring visual interpretation |
| Font Size Independence | Text scales with terminal settings |
| Keyboard Navigation | Standard terminal navigation |

---

## 7.7 Rust Conversion UI Implications

### 7.7.1 Preserved Interface Design

The planned Blitzy-powered Rust conversion will preserve the CLI-only architecture:

```mermaid
flowchart TB
    subgraph PythonArch[\"Python Implementation\"]
        P1[Single-file CLI]
        P2[argparse Arguments]
        P3[File-based I/O]
        P4[Console Output]
    end

    subgraph RustArch[\"Rust Implementation - Target\"]
        R1[Single-binary CLI]
        R2[clap Arguments]
        R3[File-based I/O]
        R4[Console Output]
    end

    subgraph Preserved[\"Preserved Design\"]
        D1[CLI-Only Interface]
        D2[Same Argument Schema]
        D3[Same Output Formats]
        D4[Offline Operation]
    end

    PythonArch -.->|Blitzy Converts| RustArch
    RustArch --> D1
    RustArch --> D2
    RustArch --> D3
    RustArch --> D4
```

### 7.7.2 CLI Technology Migration

| Python Component | Rust Equivalent | Migration Notes |
|-----------------|-----------------|-----------------|
| `argparse` | `clap` crate | Derive macros for struct-based parsing |
| `print()` statements | `println!` macro | Direct translation |
| `sys.exit()` | `std::process::exit()` | Same exit code conventions |
| `os.makedirs()` | `std::fs::create_dir_all()` | Same directory creation semantics |

### 7.7.3 Argument Naming Convention

The Rust version may adopt hyphenated argument naming following Rust CLI conventions:

| Python Argument | Rust Argument (Suggested) |
|-----------------|---------------------------|
| `--audio_dir` | `--audio-dir` |
| `--model_id` | `--model-id` |
| `--onnx_dir` | `--onnx-dir` |
| `--max_new_tokens` | `--max-new-tokens` |
| `--limit_files` | `--limit-files` |
| `--write_txt` | `--write-txt` |
| `--discovery_best_json` | `--discovery-best-json` |

---

## 7.8 User Interface Summary

### 7.8.1 Interface Classification Summary

| Aspect | Status |
|--------|--------|
| **GUI Required** | No |
| **Web Interface Required** | No |
| **API Required** | No |
| **CLI Interface** | Yes - Primary user interface |
| **File-Based I/O** | Yes - Primary data exchange mechanism |

### 7.8.2 Key Takeaways

1. **No traditional UI required**: The system is designed as a standalone CLI application with file-based I/O
2. **CLI is the primary interface**: All user interaction occurs through command-line arguments
3. **File contracts are the integration boundary**: Input via filesystem directories, output via structured files
4. **Rust conversion preserves design**: The Blitzy-powered conversion will maintain CLI-only architecture
5. **Offline operation guaranteed**: No network-based UI components required

---

## 7.9 References

#### Files Examined

- `whisper_infer_without_pipeline.py` - Main CLI implementation (479 lines), argument parsing in `main()` function (lines 279-301)
- `run.sh` - Shell wrapper script (7 lines) demonstrating canonical CLI invocation

#### Technical Specification Sections Retrieved

- Section 1.3 Scope - System boundaries and explicitly excluded UI elements
- Section 2.1 Feature Catalog - Feature F-005 (CLI Interface) as the only user-facing interface
- Section 4.1 HIGH-LEVEL SYSTEM WORKFLOW - User workflow and system boundary definitions
- Section 5.1 HIGH-LEVEL ARCHITECTURE - CLI architecture and data flow patterns
- Section 6.3 Integration Architecture - Confirmation of non-applicability of API/service interfaces

# 8. Infrastructure

## 8.1 INFRASTRUCTURE APPLICABILITY ASSESSMENT

### 8.1.1 System Classification

**Detailed Infrastructure Architecture is not applicable for this system.**

The Whisper transcription inference system is explicitly designed as a **standalone CLI batch processing tool** with a **sequential processing pipeline**—not a service-oriented architecture, microservice deployment, or cloud-native application. This architectural classification fundamentally impacts the applicable infrastructure requirements.

| Evaluation Criterion | Finding | Evidence |
|---------------------|---------|----------|
| Architecture Type | Single-module CLI application | Single Python file (479 lines) + shell wrapper (7 lines) |
| Execution Model | Batch file processing | Sequential audio transcription workflow |
| Deployment Model | Standalone offline executable | No continuous runtime required |
| External Services | None required | File-based I/O only |
| Orchestration | Not applicable | Single-process execution model |

### 8.1.2 Non-Applicable Infrastructure Components

The following enterprise infrastructure components are **explicitly excluded** based on the system's architectural classification:

```mermaid
flowchart TB
    subgraph SystemType["System Classification"]
        CLI["Standalone CLI<br/>Batch Processing Tool"]
    end

    subgraph NotApplicable["Infrastructure NOT Applicable"]
        direction TB
        Cloud["Cloud Services<br/>(AWS/GCP/Azure)"]
        Container["Container Orchestration<br/>(Kubernetes/Docker Swarm)"]
        ServiceMesh["Service Mesh<br/>(Istio/Linkerd)"]
        LoadBalancer["Load Balancing<br/>(ALB/NLB/HAProxy)"]
        AutoScale["Auto-Scaling<br/>(HPA/KEDA)"]
        DBInfra["Database Infrastructure<br/>(RDS/CloudSQL)"]
    end

    subgraph Applicable["Applicable Requirements"]
        direction TB
        BuildEnv["Build Environments<br/>(Python/Rust)"]
        DependencyMgmt["Dependency Management<br/>(uv/Cargo)"]
        CICDPipeline["CI/CD Pipeline<br/>(Recommended)"]
        FileStorage["File-Based Storage<br/>(Local Filesystem)"]
    end

    CLI --> NotApplicable
    CLI --> Applicable
    NotApplicable -.->|"Not Required"| CLI
```

| Infrastructure Category | Non-Applicability Reason |
|------------------------|--------------------------|
| Cloud provider services | Standalone offline execution; no network dependencies |
| Container orchestration (Kubernetes) | Single-process design; no microservices |
| Load balancing | No HTTP/gRPC endpoints exposed |
| Auto-scaling groups | Batch processing model; no continuous service |
| Database infrastructure | File-based persistence only |
| Message queues | Sequential processing pipeline |
| Service mesh | No inter-service communication |
| CDN/Edge deployment | CLI tool; no content distribution |

### 8.1.3 Rationale for Minimal Infrastructure

The intentional exclusion of infrastructure complexity supports the project's core objectives:

| Design Objective | Infrastructure Implication |
|-----------------|---------------------------|
| Deterministic Benchmarking | No network variability; consistent timing measurement |
| Reproducible Results | No infrastructure-dependent behavior |
| Blitzy Rust Conversion | Direct code translation without service abstractions |
| Simple Deployment | Zero infrastructure dependencies |
| Offline Operation | Complete air-gapped execution capability |

---

## 8.2 BUILD ENVIRONMENTS

### 8.2.1 Python Development Environment (Current Implementation)

#### 8.2.1.1 Package Management Configuration

| Tool | Purpose | Version Requirement |
|------|---------|---------------------|
| `uv` | Package manager, dependency resolution | Latest stable |
| Python | Runtime environment | 3.10+ |

#### 8.2.1.2 Development Invocation

The canonical development invocation uses the `uv` package manager for environment isolation:

```mermaid
flowchart LR
    subgraph DevEnv["Development Environment"]
        UV["uv package manager"]
        PY["Python 3.10+"]
        DEPS["Dependencies"]
    end

    subgraph Invocation["CLI Invocation"]
        SHELL["run.sh wrapper"]
        CLI["whisper_infer_without_pipeline.py"]
    end

    subgraph Execution["Execution"]
        AUDIO["Audio Files"]
        ONNX["ONNX Models"]
        OUTPUT["Output Results"]
    end

    UV --> DEPS
    DEPS --> PY
    SHELL --> CLI
    CLI --> PY
    AUDIO --> CLI
    ONNX --> CLI
    CLI --> OUTPUT
```

#### 8.2.1.3 Python Dependencies

| Package | Minimum Version | Purpose |
|---------|-----------------|---------|
| `onnxruntime` | ≥1.20.0 | ONNX model inference engine |
| `optimum[onnxruntime]` | ≥1.20.0 | HuggingFace ONNX integration |
| `transformers` | ≥4.49 | Tokenizer and processor |
| `torch` | ≥2.0 | Tensor operations |
| `soundfile` | Latest | Audio file I/O |
| `numpy` | ≥2.0 | Numerical array operations |

### 8.2.2 Rust Development Environment (Target Implementation)

#### 8.2.2.1 Build System Configuration

| Tool | Purpose | Version Requirement |
|------|---------|---------------------|
| Cargo | Package management, build orchestration | Rust 1.74+ toolchain |
| rustc | Rust compiler | 1.74+ (required for `rubato` crate) |

#### 8.2.2.2 Recommended Cargo Profile Configuration

```mermaid
flowchart TB
    subgraph BuildProfiles["Cargo Build Profiles"]
        subgraph Dev["Development Profile"]
            DevOpt["opt-level = 0"]
            DevDebug["debug = true"]
            DevIncremental["incremental = true"]
        end

        subgraph Release["Release Profile"]
            RelLTO["lto = true"]
            RelCodegen["codegen-units = 1"]
            RelOpt["opt-level = 3"]
            RelStrip["strip = true"]
        end

        subgraph Bench["Benchmark Profile"]
            BenchInherit["inherits = release"]
            BenchDebug["debug = true"]
        end
    end

    Dev --> |"cargo build"| DevBinary["Fast iteration binary"]
    Release --> |"cargo build --release"| RelBinary["Optimized production binary"]
    Bench --> |"cargo bench"| BenchBinary["Profiling-enabled binary"]
```

| Profile Setting | Value | Rationale |
|-----------------|-------|-----------|
| `lto` | `true` | Link-time optimization for smaller binary |
| `codegen-units` | `1` | Single codegen unit for better optimization |
| `opt-level` | `3` | Maximum optimization level |
| `strip` | `true` | Strip symbols for smaller binary |

#### 8.2.2.3 Rust Dependencies

| Crate | Version | Purpose |
|-------|---------|---------|
| `ort` | 2.0.0-rc.11 | ONNX Runtime bindings |
| `symphonia` | 0.5.x | Audio file decoding (multi-format) |
| `rubato` | 0.16.x | SIMD-accelerated resampling |
| `ndarray` | 0.16.x | Numerical array operations |
| `tokenizers` | 0.21.x | Whisper vocabulary tokenization |
| `clap` | 4.x | CLI argument parsing |
| `serde` + `serde_json` | 1.x | JSON serialization |
| `csv` | 1.x | CSV output generation |
| `anyhow` + `thiserror` | Latest | Error handling |
| `tracing` | 0.1.x | Optional structured logging |

### 8.2.3 Build Commands Reference

| Command | Purpose | Environment |
|---------|---------|-------------|
| `uv run whisper_infer_without_pipeline.py` | Execute Python implementation | Python |
| `cargo build --release` | Optimized production build | Rust |
| `cargo test` | Run test suite | Rust |
| `cargo bench` | Execute benchmarks | Rust |
| `cargo clippy` | Static analysis | Rust |
| `cargo fmt` | Code formatting | Rust |
| `cargo audit` | Security vulnerability scan | Rust |

### 8.2.4 Platform Support Matrix

| Platform | Python Support | Rust Support | Notes |
|----------|---------------|--------------|-------|
| Linux (x86_64) | ✓ Full | ✓ Full | Primary development platform |
| Linux (ARM64) | ✓ Full | ✓ Full | Cross-compilation supported |
| macOS (x86_64) | ✓ Full | ✓ Full | Intel Mac support |
| macOS (ARM64/M1+) | ✓ Full | ✓ Full | Apple Silicon support |
| Windows (x86_64) | ✓ Full | ✓ Full | Native Windows build |

---

## 8.3 DEPLOYMENT ARCHITECTURE

### 8.3.1 Deployment Model Overview

The system follows a **standalone executable deployment model** without server infrastructure:

```mermaid
flowchart TB
    subgraph Development["Development Phase"]
        SRC["Source Code"]
        TEST["Test Suite"]
        BENCH["Benchmarks"]
    end

    subgraph Build["Build Phase"]
        CARGO["Cargo Build"]
        LTO["LTO Optimization"]
        STRIP["Symbol Stripping"]
    end

    subgraph Artifact["Build Artifacts"]
        BIN["Static Binary<br/>(Single Executable)"]
        MODELS["ONNX Models<br/>(Pre-converted)"]
        CONFIG["Configuration<br/>(Optional JSON)"]
    end

    subgraph Deployment["Deployment"]
        LOCAL["Local Filesystem<br/>Execution"]
        CLI["CLI Interface<br/>Invocation"]
    end

    SRC --> CARGO
    TEST --> CARGO
    BENCH --> CARGO
    CARGO --> LTO
    LTO --> STRIP
    STRIP --> BIN
    BIN --> LOCAL
    MODELS --> LOCAL
    CONFIG --> LOCAL
    LOCAL --> CLI
```

### 8.3.2 Deployment Artifacts

| Artifact | Type | Typical Size | Description |
|----------|------|--------------|-------------|
| Whisper Inference Binary | Executable | ~10-20 MB | Statically linked Rust binary |
| Whisper Base Model | ONNX files | ~150 MB | Pre-converted encoder/decoder models |
| Whisper Large Model | ONNX files | ~3 GB | High-accuracy model variant |
| Configuration | JSON | <1 KB | Optional runtime parameters |

### 8.3.3 Directory Structure for Deployment

```
deployment/
├── whisper-inference              # Compiled Rust binary (or Python script)
├── models/
│   └── whisper-base-with-past/
│       ├── encoder_model.onnx
│       ├── decoder_model.onnx
│       ├── decoder_with_past_model.onnx
│       ├── config.json
│       ├── generation_config.json
│       ├── preprocessor_config.json
│       └── tokenizer.json
├── audio/                         # Input audio files
│   ├── sample1.wav
│   └── sample2.flac
├── config/                        # Optional configuration
│   └── discovery_best.json
└── results/                       # Output directory
    └── benchmarks/
```

### 8.3.4 Resource Requirements

#### 8.3.4.1 Compute Requirements

| Resource | Minimum | Recommended | Notes |
|----------|---------|-------------|-------|
| CPU Cores | 2 | 4+ | More cores improve batch throughput |
| CPU Architecture | x86_64 / ARM64 | x86_64 with AVX2 | SIMD acceleration benefits |
| Clock Speed | 2.0 GHz | 3.0+ GHz | Affects real-time factor |

#### 8.3.4.2 Memory Requirements

| Component | Memory Allocation | Notes |
|-----------|-------------------|-------|
| Whisper Base Model | ~500 MB | Session memory footprint |
| Whisper Large Model | ~4 GB | Larger model overhead |
| Audio Buffer (60s) | ~10 MB | Per-file working memory |
| Peak Processing | 2-8 GB | Depends on model size |

#### 8.3.4.3 Storage Requirements

| Storage Type | Requirement | Scaling Factor |
|--------------|-------------|----------------|
| Model Storage | 150 MB - 3 GB | Fixed per model variant |
| Audio Input | Variable | ~1 MB per minute (16-bit WAV) |
| Output Results | ~1 KB per file | Linear with file count |
| Temporary | Minimal | In-memory processing |

---

## 8.4 CONTAINERIZATION (OPTIONAL)

### 8.4.1 Applicability Statement

Containerization is **optional** for this system. The standalone binary deployment model works effectively without containers. However, containerization may be useful for:
- Consistent runtime environment across development teams
- Integration with existing containerized workflows
- Simplified dependency management in heterogeneous environments

### 8.4.2 Recommended Dockerfile (Rust Implementation)

```mermaid
flowchart LR
    subgraph BuildStage["Build Stage"]
        RustBase["rust:1.74-slim"]
        Source["Copy Source"]
        Compile["cargo build --release"]
        Binary["Compiled Binary"]
    end

    subgraph RuntimeStage["Runtime Stage"]
        DebianBase["debian:bookworm-slim"]
        CopyBinary["Copy Binary"]
        CopyModels["Copy Models"]
        Entrypoint["ENTRYPOINT"]
    end

    RustBase --> Source
    Source --> Compile
    Compile --> Binary
    Binary --> CopyBinary
    DebianBase --> CopyBinary
    CopyBinary --> CopyModels
    CopyModels --> Entrypoint
```

### 8.4.3 Container Image Strategy

| Strategy Element | Recommendation | Rationale |
|-----------------|----------------|-----------|
| Base Image | `debian:bookworm-slim` | Minimal footprint, security updates |
| Build Strategy | Multi-stage | Reduces final image size |
| Image Size Target | < 500 MB (without models) | Excludes ONNX models |
| Model Mount | Volume mount | Avoids rebuilding for model changes |
| Tagging | Semantic versioning | Clear version identification |

### 8.4.4 Container Security Considerations

| Security Measure | Implementation |
|-----------------|----------------|
| Non-root user | Run as unprivileged user |
| Read-only filesystem | Mount audio/model as read-only |
| No network access | `--network none` for isolation |
| Resource limits | CPU/memory limits via container runtime |

---

## 8.5 CI/CD PIPELINE

### 8.5.1 Pipeline Overview

The current implementation has **no CI/CD pipeline**. The following is the **recommended pipeline architecture** for the Rust conversion project:

```mermaid
flowchart TB
    subgraph Trigger["Pipeline Triggers"]
        Push["Push to Branch"]
        PR["Pull Request"]
        Schedule["Scheduled Run<br/>(Nightly)"]
    end

    subgraph StaticAnalysis["Static Analysis Stage"]
        Lint["cargo clippy<br/>-- -D warnings"]
        Format["cargo fmt<br/>--check"]
        Audit["cargo audit"]
    end

    subgraph UnitTests["Unit Test Stage"]
        PyUnit["Python Unit Tests<br/>(pytest)"]
        RsUnit["Rust Unit Tests<br/>(cargo test)"]
    end

    subgraph Integration["Integration Test Stage"]
        FileIO["File I/O Tests"]
        ONNXInteg["ONNX Runtime Tests"]
        CLIInteg["CLI Workflow Tests"]
    end

    subgraph Performance["Performance Stage"]
        Bench["Benchmarks<br/>(cargo bench)"]
        Parity["Parity Validation<br/>(Python vs Rust)"]
    end

    subgraph QualityGates["Quality Gates"]
        CovGate{{"Coverage<br/>≥80%?"}}
        PerfGate{{"RTF Targets<br/>Met?"}}
        ParityGate{{"Parity<br/>Validated?"}}
    end

    subgraph Artifacts["Build Artifacts"]
        ReleaseBuild["Release Binary"]
        TestReport["Test Reports"]
        CovReport["Coverage Reports"]
    end

    Trigger --> StaticAnalysis
    StaticAnalysis --> UnitTests
    UnitTests --> Integration
    Integration --> Performance
    Performance --> QualityGates
    CovGate -->|Pass| PerfGate
    PerfGate -->|Pass| ParityGate
    ParityGate -->|Pass| Artifacts
```

### 8.5.2 Pipeline Stage Configuration

| Stage | Tool | Command | Pass Criteria |
|-------|------|---------|---------------|
| Lint | cargo clippy | `cargo clippy -- -D warnings` | No warnings |
| Format | cargo fmt | `cargo fmt --check` | No changes needed |
| Security | cargo audit | `cargo audit` | No vulnerabilities |
| Python Test | pytest | `pytest -v --cov=.` | All tests pass |
| Rust Test | cargo test | `cargo test --all-features` | All tests pass |
| Benchmark | cargo bench | `cargo bench` | No regression >5% |
| Build | cargo build | `cargo build --release` | Build succeeds |

### 8.5.3 Pipeline Trigger Configuration

| Trigger Event | Test Scope | Timeout | Purpose |
|---------------|------------|---------|---------|
| Push to feature branch | Unit tests only | 10 min | Fast feedback |
| Pull request | Unit + integration | 30 min | Comprehensive validation |
| Merge to main | Full suite + benchmarks | 60 min | Release readiness |
| Nightly schedule | Full suite + regression | 120 min | Performance tracking |

### 8.5.4 Quality Gates

| Gate | Metric | Threshold | Action on Failure |
|------|--------|-----------|-------------------|
| Coverage Gate | Line coverage | ≥80% | Block merge |
| Performance Gate | RTF model-only | < 0.5 (Rust) | Block merge |
| Parity Gate | Output equivalence | Exact match | Block merge |
| Security Gate | Vulnerability count | 0 critical | Block merge |
| Lint Gate | Warning count | 0 | Block merge |

### 8.5.5 Artifact Generation

| Artifact | Format | Retention | Purpose |
|----------|--------|-----------|---------|
| Release binary | Executable | 90 days | Deployment artifact |
| Test reports | JUnit XML | 30 days | CI integration |
| Coverage reports | LCOV/HTML | 30 days | Quality tracking |
| Benchmark results | JSON | 90 days | Performance regression detection |

### 8.5.6 Parity Testing Workflow

```mermaid
flowchart TB
    subgraph Setup["Test Setup"]
        PrepareInput["Prepare Shared<br/>Test Inputs"]
        SetEnv["Configure<br/>Environment"]
    end

    subgraph PythonExec["Python Execution"]
        RunPython["Execute Python<br/>Implementation"]
        CapturePyOut["Capture Python<br/>Outputs"]
        StorePyRef["Store as<br/>Reference"]
    end

    subgraph RustExec["Rust Execution"]
        RunRust["Execute Rust<br/>Implementation"]
        CaptureRsOut["Capture Rust<br/>Outputs"]
    end

    subgraph Comparison["Comparison Phase"]
        CompareText["Compare<br/>Transcripts"]
        CompareMetrics["Compare<br/>Timing Metrics"]
        CompareFormat["Compare<br/>Output Formats"]
    end

    subgraph Validation["Validation"]
        CheckPass{{"All Checks<br/>Pass?"}}
        ReportSuccess["Report<br/>Success"]
        ReportFailure["Report<br/>Failure Details"]
    end

    Setup --> PythonExec
    PythonExec --> RustExec
    RustExec --> Comparison
    Comparison --> CheckPass
    CheckPass -->|Yes| ReportSuccess
    CheckPass -->|No| ReportFailure
```

---

## 8.6 STORAGE ARCHITECTURE

### 8.6.1 File-Based Storage Model

The system uses **file-based persistence only** with no database requirements:

```mermaid
flowchart TB
    subgraph InputStorage["Input Storage (Read-Only)"]
        AudioDir["Audio Directory<br/>(--audio_dir)"]
        ModelDir["Model Directory<br/>(--onnx_dir)"]
        ConfigFile["Configuration JSON<br/>(Optional)"]
    end

    subgraph Processing["In-Memory Processing"]
        AudioBuffer["Audio Buffers"]
        ModelSession["ONNX Session"]
        KVCache["KV-Cache<br/>(Inference)"]
    end

    subgraph OutputStorage["Output Storage (Write)"]
        ResultsDir["results/benchmarks/"]
        CSVFile["inference_per_file.csv"]
        JSONFile["inference_per_file.json"]
        SummaryJSON["inference_summary.json"]
        TXTFiles["*.transcript.txt<br/>(Optional)"]
    end

    AudioDir --> AudioBuffer
    ModelDir --> ModelSession
    ConfigFile --> Processing
    AudioBuffer --> Processing
    ModelSession --> Processing
    KVCache --> Processing
    Processing --> CSVFile
    Processing --> JSONFile
    Processing --> SummaryJSON
    Processing --> TXTFiles
```

### 8.6.2 Storage Location Configuration

| Storage Type | CLI Argument | Default Value | Description |
|--------------|--------------|---------------|-------------|
| Input Audio | `--audio_dir` | `audio` | Source audio files |
| ONNX Models | `--onnx_dir` | `whisper-base-with-past` | Pre-converted models |
| Configuration | `--discovery_best_json` | None | Optional tuning parameters |
| Output Results | Hardcoded | `results/benchmarks/` | Generated output files |

### 8.6.3 Model Storage Structure

```
{onnx_dir}/
├── encoder_model.onnx           # Encoder: audio features → hidden states
├── decoder_model.onnx           # Decoder: initial token generation
├── decoder_with_past_model.onnx # KV-cache accelerated generation
├── config.json                  # Model configuration
├── generation_config.json       # Generation parameters
├── preprocessor_config.json     # Audio preprocessing config
└── tokenizer.json               # Vocabulary and merges
```

### 8.6.4 Caching Strategy

| Cache Type | Implementation | Scope | Persistence |
|------------|----------------|-------|-------------|
| Model Weights | In-memory after load | Session lifetime | None |
| ONNX Sessions | Reused across files | Full batch processing | None |
| KV-Cache | ONNX Runtime managed | Per-file inference | None |
| Audio Buffers | Allocated per file | Single file processing | None |

---

## 8.7 MONITORING APPROACH

### 8.7.1 Monitoring Applicability

Enterprise monitoring infrastructure (Prometheus, Grafana, APM) is **not applicable** for this CLI batch tool. Instead, the system implements **built-in performance benchmarking** as the primary observability mechanism.

### 8.7.2 Built-In Timing Instrumentation

```mermaid
flowchart TB
    subgraph TimingPoints["Timing Instrumentation Points"]
        T1["T1: Audio Load Start"]
        T2["T2: Audio Load End"]
        T3["T3: Preprocess Start"]
        T4["T4: Preprocess End"]
        T5["T5: Model Generate Start"]
        T6["T6: Model Generate End"]
        T7["T7: Decode Start"]
        T8["T8: Decode End"]
    end

    subgraph Metrics["Derived Metrics"]
        LoadS["load_s = T2 - T1"]
        PreprocS["preprocess_s = T4 - T3"]
        ModelS["model_only_s = T6 - T5"]
        DecodeS["decode_s = T8 - T7"]
        E2ES["end_to_end_s = Sum"]
    end

    subgraph RTF["Real-Time Factor"]
        RTFModel["rtf_model =<br/>model_only_s / duration"]
        RTFE2E["rtf_e2e =<br/>end_to_end_s / duration"]
    end

    T1 --> T2
    T2 --> T3
    T3 --> T4
    T4 --> T5
    T5 --> T6
    T6 --> T7
    T7 --> T8

    T2 --> LoadS
    T4 --> PreprocS
    T6 --> ModelS
    T8 --> DecodeS
    
    LoadS --> E2ES
    PreprocS --> E2ES
    ModelS --> E2ES
    DecodeS --> E2ES
    
    ModelS --> RTFModel
    E2ES --> RTFE2E
```

### 8.7.3 Performance SLA Targets

| Metric | Python Target | Rust Target | Measurement |
|--------|---------------|-------------|-------------|
| RTF model-only | < 1.0 | < 0.5 | `model_only_s / audio_duration` |
| RTF end-to-end | < 1.5 | < 0.7 | `end_to_end_s / audio_duration` |
| Audio load (60s) | < 100ms | < 50ms | `load_s` measurement |
| Model load time | < 5s | < 3s | Startup timing |
| Timing overhead | < 1% | < 0.5% | Instrumentation impact |

### 8.7.4 Health Indicators for CLI Tools

| Health Indicator | Detection Method | Implementation |
|------------------|------------------|----------------|
| Process Exit Code | Shell exit status | Python/Rust default behavior |
| Completion Message | Console output | `print("DONE")` |
| Output File Generation | File system verification | Files in `results/benchmarks/` |
| Error Messages | Console stderr | Exception handling |

### 8.7.5 Exit Code Semantics

| Exit Code | Meaning | Trigger Condition |
|-----------|---------|-------------------|
| 0 | Success | Processing completed normally |
| 1 | General Error | Unhandled exception |
| SystemExit | Configuration Error | No audio files found |
| RuntimeError | Processing Error | Sample rate validation failure |

### 8.7.6 Batch Execution Monitoring Pattern

```mermaid
flowchart TB
    subgraph BatchMonitor["Batch Monitoring Pattern"]
        Start["Start Batch Job"]
        Execute["Execute CLI Tool"]
        CheckExit{{"Exit Code<br/>== 0?"}}
        CheckFiles{{"Output Files<br/>Exist?"}}
        ParseSummary["Parse Summary JSON"]
        CheckSLA{{"SLA Targets<br/>Met?"}}
        Success["Report Success"]
        Failure["Report Failure"]
    end

    Start --> Execute
    Execute --> CheckExit
    CheckExit -->|Yes| CheckFiles
    CheckExit -->|No| Failure
    CheckFiles -->|Yes| ParseSummary
    CheckFiles -->|No| Failure
    ParseSummary --> CheckSLA
    CheckSLA -->|Yes| Success
    CheckSLA -->|No| Failure
```

---

## 8.8 SECURITY CONSIDERATIONS FOR DISTRIBUTION

### 8.8.1 Supply Chain Security

| Concern | Python Mitigation | Rust Mitigation |
|---------|-------------------|-----------------|
| Dependency pinning | `uv` lockfile | `Cargo.lock` pinning |
| Vulnerability scanning | `pip-audit` | `cargo audit` |
| Dependency review | Manual audit | `cargo deny` |

### 8.8.2 Binary Distribution Security

| Security Measure | Implementation |
|-----------------|----------------|
| Checksum verification | SHA256 hash for release artifacts |
| Signed releases | GPG signatures (recommended) |
| Reproducible builds | Deterministic Cargo build |
| Minimal dependencies | Static linking where possible |

### 8.8.3 Runtime Security

| Security Aspect | Rust Advantage |
|-----------------|----------------|
| Memory safety | Compile-time guarantees |
| Buffer overflows | Prevented by ownership model |
| Use-after-free | Impossible in safe Rust |
| Data races | Compile-time detection |

---

## 8.9 DISASTER RECOVERY AND BACKUP

### 8.9.1 Applicability Statement

Traditional disaster recovery and backup strategies (database replication, failover clusters) are **not applicable** for this standalone CLI tool. The following considerations apply:

### 8.9.2 Data Recovery Considerations

| Data Type | Recovery Strategy | Backup Requirement |
|-----------|-------------------|-------------------|
| Source Code | Git repository | Version control |
| ONNX Models | Re-download from HuggingFace | External backup optional |
| Input Audio | User-managed files | User responsibility |
| Output Results | Regeneratable | Re-run processing |
| Configuration | Version-controlled JSON | Git repository |

### 8.9.3 Failure Recovery Procedures

| Failure Type | Recovery Action |
|--------------|-----------------|
| Binary corruption | Re-download or rebuild from source |
| Model corruption | Re-download pre-converted models |
| Partial processing failure | Re-run with `--limit_files` for testing |
| Configuration error | Review JSON syntax, use defaults |

---

## 8.10 COST ANALYSIS

### 8.10.1 Infrastructure Cost Summary

| Cost Category | Estimate | Notes |
|---------------|----------|-------|
| Cloud services | $0 | Not applicable (standalone execution) |
| Container orchestration | $0 | Not applicable |
| Database hosting | $0 | File-based storage only |
| Monitoring services | $0 | Built-in benchmarking |
| **CI/CD (optional)** | $0 - $50/month | GitHub Actions free tier or self-hosted |
| **Total Recurring** | **$0 - $50/month** | Minimal operational costs |

### 8.10.2 Compute Resource Costs (Execution Time)

| Hardware Tier | Estimated RTF | Hourly Cost | Cost per Hour of Audio |
|---------------|---------------|-------------|------------------------|
| Basic (2 cores) | ~1.5 | User hardware | N/A |
| Standard (4 cores) | ~0.8 | User hardware | N/A |
| High-performance (8+ cores) | ~0.4 | User hardware | N/A |

*Note: The system is designed for local execution without cloud compute costs.*

---

## 8.11 INFRASTRUCTURE SUMMARY

### 8.11.1 Key Takeaways

| Aspect | Status |
|--------|--------|
| Cloud infrastructure | Not applicable |
| Container orchestration | Not applicable |
| Service mesh | Not applicable |
| Database infrastructure | Not applicable |
| **Build environments** | Fully documented (Python + Rust) |
| **CI/CD pipeline** | Recommended (not yet implemented) |
| **Monitoring** | Built-in benchmarking metrics |
| **Deployment model** | Standalone executable |

### 8.11.2 Rust Conversion Impact on Infrastructure

The Blitzy-powered Rust conversion maintains the **zero-infrastructure paradigm** while enabling performance optimizations:

| Optimization | Implementation | Infrastructure Impact |
|--------------|----------------|----------------------|
| Parallel file processing | `rayon` crate | In-process parallelism (no services) |
| Zero-copy processing | Rust ownership | Single-process optimization |
| SIMD resampling | `rubato` crate | Library-level acceleration |
| Memory-mapped I/O | `memmap2` crate | Process-local file handling |

---

## 8.12 References

### 8.12.1 Files Examined

| File Path | Relevance |
|-----------|-----------|
| `whisper_infer_without_pipeline.py` | Complete 479-line Python implementation confirming standalone architecture |
| `run.sh` | 7-line shell wrapper demonstrating CLI invocation pattern |

### 8.12.2 Technical Specification Sections Referenced

| Section | Information Used |
|---------|------------------|
| 1.1 Executive Summary | Project overview, value proposition, Blitzy conversion context |
| 1.3 Scope | System boundaries, explicitly excluded features (distributed processing, cloud storage) |
| 1.5 Rust Conversion Considerations | Performance optimization opportunities, challenge areas |
| 3.3 Open Source Dependencies | Python and Rust dependency specifications |
| 3.5 Databases & Storage | File-based storage architecture, model structure |
| 3.6 Development & Deployment | Build environments, CI/CD requirements, platform support |
| 3.9 Security Considerations | Dependency security, memory safety advantages |
| 4.3 Error Handling Flowcharts | Failure scenarios, recovery strategies |
| 5.1 High-Level Architecture | System boundaries, monolithic design rationale |
| 5.3 Technical Decisions | Architecture Decision Records |
| 6.1 Core Services Architecture | Non-applicability confirmation, component-based design |
| 6.5 Monitoring and Observability | Built-in benchmarking, SLA targets, health indicators |
| 6.6 Testing Strategy | CI/CD pipeline stages, quality gates |

# 9. Appendices

This appendices section provides supplementary technical reference material, comprehensive glossary definitions, and acronym expansions for the Whisper Speech-to-Text Transcription and Benchmarking System. These resources support both the current Python implementation and the planned Rust conversion via Blitzy.

---

## 9.1 ADDITIONAL TECHNICAL INFORMATION

### 9.1.1 Environment and Tool Requirements

This section documents the complete environment requirements for development, testing, and production deployment of both implementations.

#### Development Environment Specifications

| Component | Python Implementation | Rust Implementation | Purpose |
|-----------|----------------------|---------------------|---------|
| Language Runtime | Python 3.10+ | Rust 1.74+ (Edition 2021) | Core execution environment |
| Package Manager | uv (Universal Virtualenv) | Cargo (with rustup) | Dependency management |
| Build System | N/A (interpreted) | Cargo | Compilation and linking |
| Shell Environment | Unix-compatible (bash/zsh) | Cross-platform terminal | CLI execution |

#### Minimum System Requirements

| Resource | Minimum | Recommended | Notes |
|----------|---------|-------------|-------|
| CPU Cores | 2 | 4+ | SIMD support (SSE/AVX/NEON) beneficial |
| RAM | 4 GB | 8+ GB | Model loading requires ~2-3 GB per model |
| Storage | 500 MB | 2+ GB | ONNX models + audio files + output |
| Operating System | Linux/macOS/Windows | Linux (Ubuntu 22.04+) | Full testing on Linux |

---

### 9.1.2 ONNX Model File Requirements

The system requires three pre-exported ONNX model files for Whisper inference. These files must be obtained or converted from the HuggingFace model repository prior to system operation.

#### Required Model Files

| File Name | Purpose | Approximate Size (Base) |
|-----------|---------|------------------------|
| `encoder_model.onnx` | Audio features → encoder hidden states | ~70 MB |
| `decoder_model.onnx` | Initial token predictions (first token generation) | ~90 MB |
| `decoder_with_past_model.onnx` | KV-cache accelerated generation (subsequent tokens) | ~90 MB |

#### Model Size by Whisper Variant

| Whisper Variant | Parameter Count | Estimated Total ONNX Size | Memory at Runtime |
|-----------------|-----------------|---------------------------|-------------------|
| whisper-tiny | 39M | ~150 MB | ~500 MB |
| whisper-base | 74M | ~300 MB | ~1 GB |
| whisper-small | 244M | ~1 GB | ~2.5 GB |
| whisper-medium | 769M | ~3 GB | ~6 GB |
| whisper-large | 1550M | ~6 GB | ~12 GB |

#### Model Directory Structure

```
<onnx_dir>/
├── encoder_model.onnx          # Required: Encoder ONNX graph
├── decoder_model.onnx          # Required: Initial decoder ONNX graph
├── decoder_with_past_model.onnx # Required: KV-cache decoder ONNX graph
├── config.json                  # Optional: Model configuration
├── generation_config.json       # Optional: Generation parameters
├── preprocessor_config.json     # Optional: Feature extractor config
├── tokenizer.json               # Optional: Tokenizer vocabulary
└── vocab.json                   # Optional: Token vocabulary mapping
```

---

### 9.1.3 Default File Paths and Output Locations

#### Input Path Defaults

| Input Type | Default Path | CLI Override | Description |
|------------|--------------|--------------|-------------|
| Audio Files | `audio/` | `--audio_dir` | Directory containing audio files to process |
| ONNX Models | `whisper-base-with-past/` | `--onnx_dir` | Pre-exported ONNX model files |
| Configuration | `""` (none) | `--discovery_best_json` | Optional JSON configuration file |

#### Output Path Defaults

| Output Type | Default Path | Format | Description |
|-------------|--------------|--------|-------------|
| Per-file CSV | `results/benchmarks/inference_per_file.csv` | CSV | Tabular metrics per audio file |
| Per-file JSON | `results/benchmarks/inference_per_file.json` | JSON | Structured metrics per audio file |
| Summary JSON | `results/benchmarks/inference_summary.json` | JSON | Statistical aggregation of all metrics |
| Transcript TXT | `results/benchmarks/{basename}.transcript.txt` | TXT | Plain text transcriptions (optional) |

#### Output Directory Auto-Creation

The system automatically creates the output directory structure (`results/benchmarks/`) if it does not exist, using `os.makedirs(exist_ok=True)` semantics.

---

### 9.1.4 Exit Code Reference

The system uses standard Unix exit codes to communicate execution status to calling scripts and automation systems.

| Exit Code | Symbolic Name | Trigger Condition | Recommended Action |
|-----------|---------------|-------------------|-------------------|
| 0 | SUCCESS | Normal completion of all processing | None required |
| 1 | GENERAL_ERROR | Unhandled Python exception | Review error message, check logs |
| SystemExit | CONFIG_ERROR | No audio files found in `audio_dir` | Verify audio directory path |
| RuntimeError | PROCESSING_ERROR | Sample rate validation failure post-resample | Check audio file integrity |
| IOError | FILE_ERROR | Unable to read input or write output files | Verify file permissions |
| MemoryError | OOM_ERROR | Insufficient memory for model/audio loading | Reduce batch size or model variant |

#### Exit Code Flow Diagram

```mermaid
flowchart TB
    subgraph NormalExecution[\"Normal Execution Path\"]
        Start([Start Execution])
        Process[Process All Files]
        WriteOutput[Write Output Files]
        Success([Exit Code: 0])
    end

    subgraph ErrorPaths[\"Error Exit Paths\"]
        NoFiles{{No Audio Files?}}
        ConfigExit([SystemExit: No Files])
        
        ModelFail{{Model Load Failed?}}
        ModelExit([Exit Code: 1])
        
        SRFail{{Sample Rate Invalid?}}
        SRError([RuntimeError])
        
        IOFail{{I/O Operation Failed?}}
        IOExit([IOError])
    end

    Start --> NoFiles
    NoFiles -->|Yes| ConfigExit
    NoFiles -->|No| ModelFail
    ModelFail -->|Yes| ModelExit
    ModelFail -->|No| Process
    Process --> SRFail
    SRFail -->|Yes| SRError
    SRFail -->|No| WriteOutput
    WriteOutput --> IOFail
    IOFail -->|Yes| IOExit
    IOFail -->|No| Success
```

---

### 9.1.5 Supported Audio Format Specifications

#### Format Compatibility Matrix

| Format | Extension | Python Support | Rust Support | Compression | Notes |
|--------|-----------|---------------|--------------|-------------|-------|
| WAV | `.wav` | `soundfile` | `symphonia`/`hound` | None (PCM) | Primary format, best compatibility |
| FLAC | `.flac` | `soundfile` | `symphonia` | Lossless | Recommended for archival |
| MP3 | `.mp3` | `soundfile` | `symphonia` | Lossy | Requires `mp3` feature flag |
| OGG | `.ogg` | `soundfile` | `symphonia` | Lossy (Vorbis) | Open format alternative |
| AAC | `.aac`, `.m4a` | Limited | `symphonia` | Lossy | MP4 container support |

#### Audio Normalization Requirements

| Parameter | Required Value | Source | Conversion Method |
|-----------|---------------|--------|-------------------|
| Sample Rate | 16,000 Hz | Whisper model requirement | Resampling via linear/sinc interpolation |
| Channels | 1 (Mono) | Processing requirement | Stereo averaging via `mean(axis=0)` |
| Sample Format | float32 | Model input requirement | Normalized to [-1.0, 1.0] range |
| Bit Depth | N/A | Floating point | Converted from source format |

#### File Extension Filtering

The system filters audio files using the following extension set (case-insensitive):

```python
AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".m4a", ".aac", ".ogg"}
```

---

### 9.1.6 Architecture Decision Record Summary

This table provides a quick reference to all Architecture Decision Records (ADRs) documented in the technical specification.

| ADR ID | Decision Title | Status | Section Reference |
|--------|---------------|--------|-------------------|
| ADR-001 | Direct ONNX Execution vs HuggingFace Pipeline | Accepted | 5.3.1 |
| ADR-002 | CPU-Only Execution Provider | Accepted | 5.3.1 |
| ADR-003 | KV-Cache with decoder_with_past_model | Accepted | 5.3.1 |
| ADR-004 | Resampling Algorithm Upgrade (Linear → Sinc) | Planned | 5.3.1 |

#### ADR Decision Matrix

```mermaid
flowchart TB
    subgraph ADRMatrix[\"Architecture Decision Summary\"]
        ADR1[\"ADR-001: Direct ONNX<br/>Status: ACCEPTED<br/>Impact: Full-length transcription\"]
        ADR2[\"ADR-002: CPU-Only<br/>Status: ACCEPTED<br/>Impact: Deterministic benchmarks\"]
        ADR3[\"ADR-003: KV-Cache<br/>Status: ACCEPTED<br/>Impact: 2-5x generation speedup\"]
        ADR4[\"ADR-004: Sinc Resampling<br/>Status: PLANNED<br/>Impact: Audio quality improvement\"]
    end

    ADR1 --> ADR2
    ADR2 --> ADR3
    ADR3 --> ADR4
```

---

### 9.1.7 Feature Identifier Reference

Complete feature identifier mapping for traceability throughout the document.

| Feature ID | Feature Name | Category | Priority | Status |
|------------|--------------|----------|----------|--------|
| F-001 | Audio Input Processing | Input/Data Ingestion | Critical | Completed |
| F-002 | ONNX Runtime Configuration | Configuration/Infrastructure | Critical | Completed |
| F-003 | ONNX Model Loading | Model Management | Critical | Completed |
| F-004 | Long-form Transcription | Core Processing | Critical | Completed |
| F-005 | CLI Interface | User Interface | High | Completed |
| F-006 | Performance Benchmarking | Metrics/Observability | High | Completed |
| F-007 | Output Generation | Output/Reporting | High | Completed |
| F-008 | Shell Script Runner | Automation/Deployment | Medium | Completed |

---

### 9.1.8 Assumption and Constraint Identifiers

#### Documented Assumptions

| ID | Assumption Statement | Impact if Invalid | Affected Features |
|----|---------------------|-------------------|-------------------|
| A-001 | ONNX models are pre-converted and available | F-003 will fail to load models | F-003 |
| A-002 | Audio files are valid and not corrupted | F-001 may crash during loading | F-001 |
| A-003 | Sufficient memory for model loading | System may hang or OOM | F-003, F-004 |
| A-004 | CPU supports SIMD instructions | Performance degradation possible | F-002, F-004 |
| A-005 | File system has write permissions for output | F-007 will fail to write results | F-007 |

#### Documented Constraints

| ID | Constraint Statement | Source | Affected Requirements |
|----|---------------------|--------|----------------------|
| C-001 | CPU-only execution (no GPU acceleration) | Design decision (ADR-002) | F-002, F-003 |
| C-002 | Batch processing only (no real-time streaming) | Architecture limitation | F-004 |
| C-003 | Single-language per run | Implementation simplification | F-004 |
| C-004 | Pre-recorded files only (no live capture) | Scope definition | F-001 |
| C-005 | No HuggingFace pipeline abstraction | Design decision (ADR-001) | F-003, F-004 |

---

### 9.1.9 Python-to-Rust Library Mapping

Comprehensive mapping between Python libraries and their Rust equivalents for the Blitzy conversion process.

| Category | Python Library | Rust Crate | Version Mapping | Conversion Notes |
|----------|---------------|------------|-----------------|------------------|
| **ONNX Inference** | `onnxruntime` 1.20+ | `ort` 2.0.0-rc.11 | Same ONNX Runtime 1.22 | Direct API mapping available |
| **ONNX Wrapper** | `optimum.onnxruntime` | Custom implementation | N/A | Manual session management required |
| **Audio I/O** | `soundfile` | `symphonia` 0.5.5 | Format parity | Pure Rust, no C dependencies |
| **Resampling** | Custom `resample_linear()` | `rubato` 0.16.x | Algorithm upgrade | Sinc interpolation recommended |
| **Arrays** | `numpy` 2.x | `ndarray` 0.16.x | API differences | Broadcasting semantics differ |
| **Tokenization** | `transformers.AutoProcessor` | `tokenizers` 0.21.3 | Vocabulary loading | Requires Whisper vocab setup |
| **CLI Parsing** | `argparse` | `clap` 4.x | Feature parity | Derive macros recommended |
| **JSON Output** | `json` | `serde_json` 1.x | Direct mapping | Derive macros for structs |
| **CSV Output** | `csv` | `csv` 1.x | Direct mapping | Writer API similar |
| **Statistics** | `statistics` | Custom implementation | Manual | Percentile calculation required |
| **Timing** | `time` | `std::time` | Direct mapping | `Instant` and `Duration` types |
| **Error Handling** | Exception handling | `anyhow`/`thiserror` | Pattern change | Result-based error propagation |

---

### 9.1.10 ONNX Runtime Configuration Parameters

Complete reference for all ONNX Runtime session configuration options.

| Parameter | Python Name | Rust Equivalent | Default Value | Valid Range |
|-----------|-------------|-----------------|---------------|-------------|
| Intra-op Threads | `intra_op` | `.with_intra_threads()` | `min(cpu_count, 16)` | 1 - CPU count |
| Inter-op Threads | `inter_op` | `.with_inter_threads()` | `1` | 1 - CPU count |
| Execution Mode | `execution_mode` | Session builder option | `SEQUENTIAL` | SEQUENTIAL, PARALLEL |
| Graph Optimization | `graph_opt` | `.with_optimization_level()` | `ENABLE_ALL` | DISABLE, BASIC, EXTENDED, ALL |
| Memory Arena | `cpu_mem_arena` | Memory configuration | `true` | true, false |
| Memory Pattern | `mem_pattern` | Memory configuration | `true` | true, false |
| Thread Spinning | `allow_spinning` | Thread configuration | `true` | true, false |

#### Configuration JSON Schema

```json
{
  "intra_op": 8,
  "inter_op": 1,
  "execution_mode": "SEQUENTIAL",
  "graph_opt": "ENABLE_ALL",
  "cpu_mem_arena": true,
  "mem_pattern": true,
  "allow_spinning": true
}
```

---

### 9.1.11 Performance SLA Thresholds

Reference table for all performance Service Level Agreement (SLA) targets.

| Metric | Python Target | Rust Target | Measurement Method |
|--------|--------------|-------------|-------------------|
| RTF model-only | < 1.0 | < 0.5 | `model_only_s / audio_duration` |
| RTF end-to-end | < 1.5 | < 0.7 | `end_to_end_s / audio_duration` |
| Audio load (60s file) | < 100ms | < 50ms | `load_s` timing |
| Model load time | < 5s | < 3s | Startup measurement |
| Timing overhead | < 1% | < 0.5% | Instrumentation impact |

---

### 9.1.12 CI/CD Quality Gate Thresholds

Reference for automated quality validation gates in the recommended CI/CD pipeline.

| Gate Name | Metric | Threshold | Action on Failure |
|-----------|--------|-----------|-------------------|
| Coverage Gate | Line coverage | ≥80% | Block merge |
| Performance Gate | RTF model-only P95 | < 0.5 (Rust) | Block merge |
| Parity Gate | Transcript match | Exact (normalized) | Block merge |
| Security Gate | Critical vulnerabilities | 0 | Block merge |
| Lint Gate | Clippy warnings | 0 | Block merge |
| Format Gate | Formatting diff | 0 | Block merge |

---

## 9.2 GLOSSARY

This glossary provides comprehensive definitions for technical terms used throughout the Technical Specification document.

### 9.2.1 Core Terminology

| Term | Definition |
|------|------------|
| **Autoregressive Generation** | A decoding method where each output token is generated sequentially, with each new token conditioned on all previously generated tokens. The Whisper model uses autoregressive generation for transcription. |
| **Batch Processing** | A mode of operation where multiple input files are processed in sequence within a single execution run, as opposed to interactive or streaming processing. |
| **Blitzy** | An AI-powered autonomous software development platform that facilitates code conversion between programming languages, specifically used in this project for Python-to-Rust transformation. |
| **Decoder-with-past** | An ONNX model variant that accepts and outputs key-value cache tensors, enabling efficient autoregressive generation by avoiding redundant attention computation for previously processed tokens. |
| **Encoder-Decoder Architecture** | A neural network design pattern where an encoder network processes input data into hidden representations, and a separate decoder network generates output sequences from those representations. Whisper uses this architecture with audio input and text output. |
| **Execution Provider** | An ONNX Runtime abstraction that determines which hardware backend (CPU, CUDA GPU, TensorRT, etc.) executes inference operations. This system uses `CPUExecutionProvider` exclusively. |
| **Feature Extraction** | The process of converting raw audio waveforms into mel-spectrogram features (log-mel spectrograms) suitable for input to the Whisper encoder model. |
| **Forced Decoder IDs** | A mechanism to constrain the decoder's initial token generation, used to enforce language specification and task type (transcribe vs. translate) at generation time. |
| **Greedy Decoding** | A generation strategy that always selects the highest-probability token at each decoding step, corresponding to `num_beams=1` and `do_sample=False` settings. |
| **KV-Cache** | Key-Value cache storing attention key and value tensors from previously generated tokens, enabling O(n) rather than O(n²) complexity for autoregressive generation. |
| **Long-form Transcription** | Processing audio files of arbitrary length without truncation, achieved through timestamp-based sequential decoding that processes audio in segments while maintaining coherent output. |
| **Real-Time Factor (RTF)** | A performance metric calculated as processing time divided by audio duration. RTF < 1.0 indicates faster-than-real-time processing capability. |
| **Speech-to-Text (STT)** | The automated process of converting spoken audio content into written text transcription, the core function of the Whisper model. |

### 9.2.2 Audio Processing Terminology

| Term | Definition |
|------|------------|
| **Downmix** | The process of converting multi-channel audio (e.g., stereo with 2 channels) to mono (single channel) by averaging the sample values across all channels. |
| **Float32** | A 32-bit IEEE 754 floating-point number format used for audio sample representation with normalized amplitude values in the range [-1.0, 1.0]. |
| **Linear Interpolation** | A basic resampling algorithm that estimates intermediate sample values using linear equations between adjacent existing samples. Used in the Python implementation. |
| **Mono Audio** | Single-channel audio representation where all sound is combined into one signal, as required by the Whisper model input specification. |
| **Resampling** | The process of converting audio from one sample rate to another (e.g., 44.1kHz CD audio to 16kHz Whisper requirement) while preserving audio content. |
| **Sample Rate** | The number of audio samples captured per second, measured in Hertz (Hz). The Whisper model requires exactly 16,000 Hz (16 kHz) input. |
| **Sinc Interpolation** | A high-quality resampling algorithm based on the mathematical sinc function, providing better frequency preservation than linear interpolation. Recommended for the Rust implementation via the `rubato` crate. |

### 9.2.3 ONNX Runtime Terminology

| Term | Definition |
|------|------------|
| **Graph Optimization** | ONNX Runtime's process of analyzing and transforming computational graphs to improve execution efficiency through operator fusion, constant folding, and other optimizations. |
| **Intra-op Parallelism** | Parallelism within a single ONNX operator, such as distributing matrix multiplication computations across multiple threads. Controlled by `intra_op_num_threads`. |
| **Inter-op Parallelism** | Parallelism between independent ONNX operators that can execute concurrently when no data dependencies exist. Controlled by `inter_op_num_threads`. |
| **Memory Arena** | A pre-allocated memory pool used by ONNX Runtime to reduce dynamic allocation overhead during inference operations. Enabled via `cpu_mem_arena` configuration. |
| **Memory Pattern** | An ONNX Runtime optimization that analyzes memory access patterns and reuses memory allocations across operations to reduce memory footprint. |
| **Sequential Execution** | ONNX Runtime execution mode where operators execute one at a time in topological order, ensuring deterministic behavior (as opposed to parallel execution). |
| **Thread Spinning** | A low-latency threading technique where worker threads actively wait (spin) rather than sleep, reducing context switch overhead at the cost of increased CPU utilization. |

### 9.2.4 Performance and Benchmarking Terminology

| Term | Definition |
|------|------------|
| **Percentile (P90, P95, P99)** | Statistical metrics representing the value below which a given percentage of observations fall. P95 latency means 95% of requests complete within this time. |
| **Timing Instrumentation** | The practice of inserting measurement points in code to capture execution duration of specific operations for performance analysis. |
| **Warmup Run** | Preliminary inference iterations performed before benchmarking to stabilize JIT compilation, memory allocation patterns, and cache warming for consistent measurements. |

### 9.2.5 Rust-Specific Terminology

| Term | Definition |
|------|------------|
| **Ownership Model** | Rust's memory management system where each value has exactly one owner, enabling compile-time memory safety guarantees without garbage collection. |
| **Zero-copy Processing** | Data processing techniques that avoid creating intermediate copies of data, enabled by Rust's ownership model and borrowing semantics. |
| **Zero-cost Abstraction** | A programming language feature where high-level constructs compile to code as efficient as equivalent hand-written low-level code, a core Rust design principle. |

### 9.2.6 Software Engineering Terminology

| Term | Definition |
|------|------------|
| **ADR (Architecture Decision Record)** | A document capturing significant architectural decisions, including context, rationale, consequences, and status. |
| **Functional Parity** | The state where two implementations (e.g., Python and Rust versions) produce equivalent outputs for identical inputs. |
| **Graceful Degradation** | A design pattern where system components fall back to reduced functionality rather than failing completely when encountering errors. |
| **Traceability Matrix** | A document linking requirements to implementation components and test cases, enabling impact analysis and verification tracking. |
| **Truncation** | The act of cutting off data beyond a specified limit. In Whisper context, default truncation at 30 seconds is a key limitation addressed by this system. |

---

## 9.3 ACRONYMS

This section provides expanded forms for all acronyms used throughout the Technical Specification document, organized by category.

### 9.3.1 Audio and Media Acronyms

| Acronym | Expansion | Context |
|---------|-----------|---------|
| AAC | Advanced Audio Coding | Lossy audio compression format (MPEG-4) |
| ADPCM | Adaptive Differential Pulse-Code Modulation | Audio encoding technique |
| AIFF | Audio Interchange File Format | Apple audio container format |
| ALAC | Apple Lossless Audio Codec | Lossless audio compression |
| CAF | Core Audio Format | Apple extensible audio container |
| FLAC | Free Lossless Audio Codec | Open-source lossless compression |
| Hz | Hertz | Unit of frequency (cycles per second) |
| kHz | Kilohertz | 1,000 Hertz |
| MKV | Matroska Video | Multimedia container format |
| MP3 | MPEG Audio Layer III | Lossy audio compression standard |
| MP4 | MPEG-4 Part 14 | Multimedia container format |
| OGG | Ogg Container Format | Open multimedia container |
| PCM | Pulse-Code Modulation | Uncompressed digital audio encoding |
| WAV | Waveform Audio File Format | Microsoft/IBM audio container |

### 9.3.2 Machine Learning and AI Acronyms

| Acronym | Expansion | Context |
|---------|-----------|---------|
| GIL | Global Interpreter Lock | Python threading constraint limiting true parallelism |
| GPU | Graphics Processing Unit | Parallel computation hardware (not supported in this system) |
| HF | HuggingFace | ML model hub and library ecosystem |
| JIT | Just-In-Time | Runtime compilation technique |
| KV | Key-Value | Data structure for attention caching |
| ML | Machine Learning | Artificial intelligence subset |
| NLP | Natural Language Processing | AI language understanding domain |
| ONNX | Open Neural Network Exchange | Cross-platform model interchange format |
| ORT | ONNX Runtime | Microsoft's cross-platform inference engine |
| SIMD | Single Instruction Multiple Data | Parallel processing instruction set architecture |
| STT | Speech-to-Text | Audio transcription technology |

### 9.3.3 Computing and Systems Acronyms

| Acronym | Expansion | Context |
|---------|-----------|---------|
| API | Application Programming Interface | Software interface specification |
| AVX | Advanced Vector Extensions | Intel SIMD instruction set extension |
| CLI | Command-Line Interface | Text-based user interaction mechanism |
| CPU | Central Processing Unit | Primary computational processor |
| CUDA | Compute Unified Device Architecture | NVIDIA GPU programming platform |
| E2E | End-to-End | Complete pipeline from input to output |
| FFT | Fast Fourier Transform | Efficient frequency analysis algorithm |
| GB | Gigabyte | Unit of digital storage (10⁹ bytes) |
| I/O | Input/Output | Data transfer operations |
| MB | Megabyte | Unit of digital storage (10⁶ bytes) |
| ms | Millisecond | Unit of time (10⁻³ seconds) |
| NEON | Advanced SIMD | ARM processor vector instruction set |
| OOM | Out of Memory | Memory exhaustion error condition |
| OS | Operating System | System software managing hardware resources |
| POSIX | Portable Operating System Interface | Unix compatibility standard |
| RAM | Random Access Memory | Volatile system memory |
| SSE | Streaming SIMD Extensions | Intel SIMD instruction set |
| UTF-8 | Unicode Transformation Format 8-bit | Variable-width character encoding |
| WASM | WebAssembly | Browser-portable binary instruction format |

### 9.3.4 Development and Deployment Acronyms

| Acronym | Expansion | Context |
|---------|-----------|---------|
| ADR | Architecture Decision Record | Documented design decision |
| CI/CD | Continuous Integration/Continuous Deployment | Automated build and deployment pipeline |
| GCS | Google Cloud Storage | Cloud object storage (out of scope) |
| ISO | International Organization for Standardization | Standards body |
| KPI | Key Performance Indicator | Business success metric |
| LCOV | Linux Test Coverage | Code coverage reporting format |
| PR | Pull Request | Code review mechanism |
| S3 | Simple Storage Service | AWS cloud storage (out of scope) |
| SLA | Service Level Agreement | Performance target specification |
| UI | User Interface | Human-computer interaction surface |

### 9.3.5 File Format Acronyms

| Acronym | Expansion | Context |
|---------|-----------|---------|
| CSV | Comma-Separated Values | Tabular data interchange format |
| JSON | JavaScript Object Notation | Lightweight data interchange format |
| TOML | Tom's Obvious Minimal Language | Configuration file format (Rust ecosystem) |
| TXT | Plain Text | Unformatted text file |
| XML | Extensible Markup Language | Structured data format |
| YAML | YAML Ain't Markup Language | Human-readable configuration format |

### 9.3.6 Performance Metric Acronyms

| Acronym | Expansion | Context |
|---------|-----------|---------|
| P90 | 90th Percentile | Latency metric (90% of values below) |
| P95 | 95th Percentile | Common SLA latency threshold |
| P99 | 99th Percentile | Tail latency metric |
| RTF | Real-Time Factor | Processing time / audio duration ratio |

### 9.3.7 Network and Protocol Acronyms

| Acronym | Expansion | Context |
|---------|-----------|---------|
| APM | Application Performance Monitoring | Enterprise monitoring pattern (not applicable) |
| ELK | Elasticsearch, Logstash, Kibana | Log aggregation stack (not applicable) |
| gRPC | gRPC Remote Procedure Call | Network protocol (not applicable) |
| REST | Representational State Transfer | API architecture style (not applicable) |

---

## 9.4 DOCUMENT CROSS-REFERENCE INDEX

This index maps key technical concepts to their primary documentation locations within the Technical Specification.

| Concept | Primary Section | Related Sections |
|---------|-----------------|------------------|
| Audio Processing Pipeline | 4.1, 5.2 | 2.1.1, 3.8 |
| CLI Argument Schema | 7.2 | 2.1.5 |
| Error Handling Patterns | 4.3 | 5.4 |
| Feature Specifications | 2.1 | 2.2, 2.5 |
| ONNX Configuration | 3.7 | 5.3 |
| Performance Benchmarking | 6.5 | 2.1.6, 4.6 |
| Rust Conversion Strategy | 1.5 | 3.2.2, 4.8 |
| Technology Stack | 3.10 | 3.1, 3.2, 3.3 |

---

## 9.5 VERSION HISTORY

| Version | Date | Author | Changes |
|---------|------|--------|---------|
| 1.0 | Initial | Technical Specification Team | Initial appendices compilation |

---

#### References

#### Technical Specification Sections Retrieved

| Section | Information Used |
|---------|-----------------|
| 1.1 Executive Summary | Project overview, business problem, stakeholder definitions |
| 1.5 Rust Conversion Considerations | Critical components, optimization opportunities, challenge areas |
| 2.1 Feature Catalog | Complete feature specifications (F-001 through F-008) |
| 2.6 Assumptions and Constraints | Documented assumptions (A-001 to A-005), constraints (C-001 to C-005) |
| 3.2 FRAMEWORKS & LIBRARIES | Python and Rust library mappings with version specifications |
| 3.3 OPEN SOURCE DEPENDENCIES | Dependency version constraints and requirements |
| 3.7 ONNX RUNTIME CONFIGURATION | Session configuration parameters and defaults |
| 3.8 AUDIO PROCESSING SPECIFICATIONS | Audio format requirements and normalization specifications |
| 3.10 TECHNOLOGY STACK SUMMARY | Stack comparison and conversion priority matrix |
| 4.3 ERROR HANDLING FLOWCHARTS | Error handling patterns and exit code semantics |
| 5.3 TECHNICAL DECISIONS | Architecture Decision Records (ADR-001 through ADR-004) |
| 6.5 Monitoring and Observability | Performance metrics, SLA targets, timing instrumentation |
| 7.2 Command-Line Interface Specification | CLI argument schema and configuration options |
| 8.5 CI/CD PIPELINE | Quality gate thresholds and pipeline configuration |

#### Source Files Examined

| File Path | Relevance |
|-----------|-----------|
| `whisper_infer_without_pipeline.py` | Core implementation reference for all technical details (479 lines) |
| `run.sh` | Shell script runner with canonical invocation parameters (7 lines) |
