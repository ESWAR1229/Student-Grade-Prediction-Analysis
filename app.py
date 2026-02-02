import gradio as gr
import pandas as pd
from inference import predict_grades
import os

def process_file(file_obj):
    if file_obj is None:
        return None, "Please upload a file."
    
    try:
        # file_obj is a file path in recent Gradio versions or a NamedString
        file_path = file_obj.name if hasattr(file_obj, 'name') else file_obj
        
        result_df = predict_grades(file_path)
        
        if isinstance(result_df, str): # Error message
            return None, result_df
        
        output_path = "predictions_output.csv"
        result_df.to_csv(output_path, index=False)
        
        return output_path, "Predictions generated successfully! Download the file below."
    except Exception as e:
        return None, f"An error occurred: {str(e)}"

# Define Gradio Interface
with gr.Blocks(title="Student Grade Predictor", css=".gradio-container {background-color: #f0f2f6}") as demo:
    gr.Markdown("# Student Grade Predictor", elem_id="header")
    gr.Markdown("Upload an Excel (.xlsx) or CSV (.csv) file with student scores to predict their grades.")
    
    with gr.Row():
        file_input = gr.File(label="Upload Student Data", file_types=[".xlsx", ".csv"])
        
    with gr.Row():
        predict_btn = gr.Button("Predict Grades", variant="primary")
    
    with gr.Row():
        status_output = gr.Textbox(label="Status")
    
    with gr.Row():
        file_output = gr.File(label="Download Predictions")
    
    with gr.Row():
        html_output = gr.HTML(label="Predictions Preview")
    
    # ✅ UPDATED FUNCTION: no Status column, style using PREDICTED_RESULT directly
    def process_and_display(file_obj):
        path, message = process_file(file_obj)
        if path:
            df = pd.read_csv(path)

            # Detect prediction column (supports both PREDICTED_RESULT and Predicted_Result)
            pred_col = None
            if 'PREDICTED_RESULT' in df.columns:
                pred_col = 'PREDICTED_RESULT'
            elif 'Predicted_Result' in df.columns:
                pred_col = 'Predicted_Result'
            if pred_col is not None:
                df[pred_col] = df[pred_col].str.upper()

            # Generate HTML table
            html = "<div style='overflow-x:auto; max-height: 500px; overflow-y: auto;'>"
            html += "<table style='width:100%; border-collapse: collapse; font-family: Arial, sans-serif;'>"
            
            # Header
            html += "<tr style='background-color: #4CAF50; color: white;'>"
            for col in df.columns:
                html += f"<th style='padding: 12px; border: 1px solid #ddd;'>{col}</th>"
            html += "</tr>"
            
            # Rows
            for i, row in df.iterrows():
                bg_color = "#f2f2f2" if i % 2 == 0 else "white"

                # Default values
                status_val = ""
                status_color = "black"
                status_bg = bg_color

                if pred_col is not None:
                    status_val = str(row[pred_col]).lower()
                    is_fail = status_val == 'fail'
                    status_color = "red" if is_fail else "green"
                    status_bg = "#ffebee" if is_fail else "#e8f5e9"

                html += f"<tr style='background-color: {bg_color};'>"
                for col in df.columns:
                    val = row[col]
                    # Base style: bold black text
                    style = "padding: 8px; border: 1px solid #ddd; color: black; font-weight: bold;"

                    # If this is the prediction column, color it
                    if pred_col is not None and col == pred_col:
                        style += f" color: {status_color}; background-color: {status_bg};"
                    
                    html += f"<td style='{style}'>{val}</td>"
                html += "</tr>"
            
            html += "</table></div>"
            
            return path, message, html
        return None, message, ""

    predict_btn.click(
        fn=process_and_display,
        inputs=[file_input],
        outputs=[file_output, status_output, html_output]
    )

if __name__ == "__main__":
    demo.launch(share=True)
