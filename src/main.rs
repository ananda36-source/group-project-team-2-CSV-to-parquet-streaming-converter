//fn main() {
  //  println!("Hello, world!");
//}

use anyhow::{anyhow, Result};
use arrow::array::*;
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use clap::{Parser, ValueEnum};
use csv::ReaderBuilder;
use indicatif::{ProgressBar, ProgressStyle};
use parquet::arrow::ArrowWriter;
use parquet::basic::Compression;
use parquet::file::properties::WriterProperties;
use std::fs::{metadata, File};
use std::io::BufReader;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

#[derive(Parser, Debug)]
#[command(name = "csv2parquet")]
struct Args {
    #[arg(short = 'f', long)]
    input: PathBuf,

    #[arg(short, long)]
    output: PathBuf,

    #[arg(short, long, value_enum, default_value = "snappy")]
    compression: CompressionType,

    #[arg(short, long, default_value = ",")]
    delimiter: char,

    #[arg(long, default_value = "true")]
    has_header: bool,

    #[arg(long, default_value = "10000")]
    chunk_size: usize,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CompressionType {
    Snappy,
    Gzip,
    Zstd,
    None,
}

impl CompressionType {
    fn to_arrow(&self) -> Compression {
        match self {
            CompressionType::Snappy => Compression::SNAPPY,
            CompressionType::Gzip => Compression::GZIP(Default::default()),
            CompressionType::Zstd => Compression::ZSTD(Default::default()),
            CompressionType::None => Compression::UNCOMPRESSED,
        }
    }
}

struct Stats {
    rows: u64,
    chunks: u64,
    input_mb: f64,
    output_mb: f64,
}

struct Converter {
    args: Args,
    stats: Arc<Mutex<Stats>>,
}

impl Converter {
    fn new(args: Args) -> Result<Self> {
        if !args.input.exists() {
            return Err(anyhow!("Input file not found"));
        }

        let stats = Stats {
            rows: 0,
            chunks: 0,
            input_mb: metadata(&args.input)?.len() as f64 / (1024.0 * 1024.0),
            output_mb: 0.0,
        };

        Ok(Self {
            args,
            stats: Arc::new(Mutex::new(stats)),
        })
    }

    fn infer_schema(&self, sample_size: usize) -> Result<Schema> {
        let file = File::open(&self.args.input)?;
        let mut reader = ReaderBuilder::new()
            .delimiter(self.args.delimiter as u8)
            .has_headers(self.args.has_header)
            .from_reader(BufReader::new(file));

        let headers = reader.headers()?.clone();

        let mut samples = Vec::new();
        for r in reader.records().take(sample_size) {
            samples.push(r?);
        }

        let fields: Vec<Field> = headers
            .iter()
            .enumerate()
            .map(|(i, name)| {
                let dt = infer_column_type(&samples, i);
                Field::new(name, dt, true)
            })
            .collect();

        Ok(Schema::new(fields))
    }

    fn convert(&self) -> Result<Stats> {
        let schema = self.infer_schema(1000)?;
        let total_rows = self.count_rows()? - 1;

        let pb = ProgressBar::new(total_rows);
        pb.set_style(
            ProgressStyle::default_bar()
                .template("{bar:40} {pos}/{len} ({per_sec})")?
                .progress_chars("=>-"),
        );

        let file = File::create(&self.args.output)?;
        let props = WriterProperties::builder()
            .set_compression(self.args.compression.to_arrow())
            .set_max_row_group_row_count(Some(self.args.chunk_size))
            .build();

        let mut writer =
            ArrowWriter::try_new(file, Arc::new(schema.clone()), Some(props))?;

        let mut reader = ReaderBuilder::new()
            .delimiter(self.args.delimiter as u8)
            .has_headers(self.args.has_header)
            .from_reader(BufReader::new(File::open(&self.args.input)?));

        let mut batch = Vec::new();

        for result in reader.records() {
            let rec = result?;
            batch.push(rec);

            if batch.len() >= self.args.chunk_size {
                self.write_batch(&schema, &mut writer, &batch)?;
                pb.inc(batch.len() as u64);
                batch.clear();
            }
        }

        if !batch.is_empty() {
            self.write_batch(&schema, &mut writer, &batch)?;
            pb.inc(batch.len() as u64);
        }

        writer.finish()?;
        pb.finish();

        let mut stats = self.stats.lock().unwrap();
        stats.output_mb =
            metadata(&self.args.output)?.len() as f64 / (1024.0 * 1024.0);

        Ok(Stats {
            rows: stats.rows,
            chunks: stats.chunks,
            input_mb: stats.input_mb,
            output_mb: stats.output_mb,
        })
    }

    fn write_batch(
        &self,
        schema: &Schema,
        writer: &mut ArrowWriter<File>,
        rows: &[csv::StringRecord],
    ) -> Result<()> {
        let mut arrays: Vec<ArrayRef> = Vec::new();

        for (col_idx, field) in schema.fields().iter().enumerate() {
            let array: ArrayRef = match field.data_type() {
                DataType::Int64 => {
                    let values: Vec<Option<i64>> = rows
                        .iter()
                        .map(|r| {
                            r.get(col_idx)
                                .and_then(|v| {
                                    if v.is_empty() {
                                        None
                                    } else {
                                        v.parse::<i64>().ok()
                                    }
                                })
                        })
                        .collect();
                    Arc::new(Int64Array::from(values))
                }
                DataType::Float64 => {
                    let values: Vec<Option<f64>> = rows
                        .iter()
                        .map(|r| {
                            r.get(col_idx)
                                .and_then(|v| {
                                    if v.is_empty() {
                                        None
                                    } else {
                                        v.parse::<f64>().ok()
                                    }
                                })
                        })
                        .collect();
                    Arc::new(Float64Array::from(values))
                }
                _ => {
                    let values: Vec<Option<&str>> = rows
                        .iter()
                        .map(|r| r.get(col_idx).filter(|s| !s.is_empty()))
                        .collect();
                    Arc::new(StringArray::from(values))
                }
            };

            arrays.push(array);
        }

        let batch =
            RecordBatch::try_new(Arc::new(schema.clone()), arrays)?;

        writer.write(&batch)?;

        let mut stats = self.stats.lock().unwrap();
        stats.rows += rows.len() as u64;
        stats.chunks += 1;

        Ok(())
    }

    fn count_rows(&self) -> Result<u64> {
        let reader = ReaderBuilder::new()
            .delimiter(self.args.delimiter as u8)
            .has_headers(self.args.has_header)
            .from_reader(BufReader::new(File::open(&self.args.input)?));

        Ok(reader.into_records().count() as u64)
    }
}

fn infer_column_type(samples: &[csv::StringRecord], col: usize) -> DataType {
    let mut ints = 0;
    let mut floats = 0;

    for r in samples.iter().take(100) {
        if let Some(v) = r.get(col) {
            if v.parse::<i64>().is_ok() {
                ints += 1;
            } else if v.parse::<f64>().is_ok() {
                floats += 1;
            }
        }
    }

    if ints > floats && ints > samples.len() / 2 {
        DataType::Int64
    } else if floats > samples.len() / 2 {
        DataType::Float64
    } else {
        DataType::Utf8
    }
}

fn main() -> Result<()> {
    let args = Args::parse();

    let converter = Converter::new(args)?;
    let stats = converter.convert()?;

    println!("\nDone!");
    println!("Rows: {}", stats.rows);
    println!("Chunks: {}", stats.chunks);
    println!("Input: {:.2} MB", stats.input_mb);
    println!("Output: {:.2} MB", stats.output_mb);

    Ok(())
}