import argparse
import dicom2nifti
import pandas as pd
from pathlib import Path
import os
import SimpleITK as sitk



def convert_with_simpleitk(directory, output_path):
    try:
        # Ensure the output file has a valid NIfTI extension
        output_path = str(output_path)
        if not output_path.endswith(".nii.gz"):
            output_path += ".nii.gz"

        # Use SimpleITK to read the series
        reader = sitk.ImageSeriesReader()
        dicom_files = reader.GetGDCMSeriesFileNames(str(directory))
        reader.SetFileNames(dicom_files)

        # Sort slices and load the image
        image = reader.Execute()

        # Save as NIfTI
        sitk.WriteImage(image, output_path)
        print(f"Successfully converted with SimpleITK: {output_path}")
    except Exception as e:
        print(f"SimpleITK conversion failed for {directory}. Error: {e}")

def do_nifti(df, output_dir):
    """
    Converts DICOM series to NIfTI format and saves to the specified directory.
    
    Args:
        df (pd.DataFrame): DataFrame containing the input data.
        output_dir (str): Path to the output directory.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for _, row in df.iterrows():
        directory = Path(row['directory'])
        filename = str(row['subject']) + '.nii.gz'  # Ensure file has proper extension
        output_path = output_dir / filename

        try:
            #dicom2nifti.dicom_series_to_nifti(directory, os.path.join(output_dir, filename))#### old
            dicom2nifti.dicom_series_to_nifti(directory, os.path.join(output_path))#### new

            print(f"Converted and saved: {filename}")
        except Exception as e:
            print(f"Error converting {filename}: {e}")
            ### Fallback to SimpleITK is dicom2nifti failts
            print(f"Attempting conversion with SimpleITK for {filename}...")
            convert_with_simpleitk(directory, output_path)


def main():
    parser = argparse.ArgumentParser(description="Convert DICOM series to NIfTI format.")
    parser.add_argument("-i", "--input_csv", required=True, help="Path to the input CSV file.")
    parser.add_argument("-o", "--output_dir", required=True, help="Path to the output directory for NIfTI files.")

    args = parser.parse_args()

    # Read the CSV
    try:
        df = pd.read_csv(args.input_csv, dtype={'subject': str})  # keeps IDs like 001
        print(f"Loaded CSV: {args.input_csv}")
        print(df.head())
    except Exception as e:
        print(f"Error reading input CSV: {e}")
        return

    # Convert DICOM to NIfTI
    do_nifti(df, args.output_dir)

if __name__ == "__main__":
    main()