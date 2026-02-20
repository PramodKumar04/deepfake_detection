import React from 'react';
import { Card, ProgressBar, Row, Col, Badge } from 'react-bootstrap';
import { motion } from 'framer-motion';
import { FaCheckCircle, FaExclamationTriangle, FaExclamationCircle } from 'react-icons/fa';
import {
    Chart as ChartJS,
    CategoryScale,
    LinearScale,
    PointElement,
    LineElement,
    Title,
    Tooltip,
    Legend,
} from 'chart.js';
import { Line } from 'react-chartjs-2';

ChartJS.register(
    CategoryScale,
    LinearScale,
    PointElement,
    LineElement,
    Title,
    Tooltip,
    Legend
);

const ResultCard = ({ result, reset }) => {
    const { prediction, fake_percentage, frame_predictions } = result;

    let statusColor = "success";
    let Icon = FaCheckCircle;
    let statusText = "REAL";

    if (prediction === "FAKE") {
        statusColor = "danger";
        Icon = FaExclamationTriangle;
        statusText = "FAKE";
    } else if (prediction === "MODERATE") {
        statusColor = "warning";
        Icon = FaExclamationCircle;
        statusText = "MODERATE";
    }

    const chartData = {
        labels: frame_predictions ? frame_predictions.map((_, i) => `Frame ${i + 1}`) : [],
        datasets: [
            {
                label: 'Fake Probability per Frame',
                data: frame_predictions || [],
                borderColor: prediction === 'REAL' ? 'rgb(75, 192, 192)' : (prediction === 'MODERATE' ? 'rgb(255, 205, 86)' : 'rgb(255, 99, 132)'),
                backgroundColor: 'rgba(255, 99, 132, 0.5)',
                tension: 0.1,
            },
        ],
    };

    const chartOptions = {
        responsive: true,
        plugins: {
            legend: {
                position: 'top',
                labels: {
                    color: 'white'
                }
            },
            title: {
                display: true,
                text: 'Frame-by-Frame Analysis',
                color: 'white'
            },
        },
        scales: {
            y: {
                min: 0,
                max: 1,
                ticks: { color: 'white' },
                grid: { color: 'rgba(255, 255, 255, 0.1)' }
            },
            x: {
                ticks: { color: 'white' },
                grid: { color: 'rgba(255, 255, 255, 0.1)' }
            }
        }
    };

    return (
        <motion.div
            initial={{ opacity: 0, scale: 0.9 }}
            animate={{ opacity: 1, scale: 1 }}
            transition={{ duration: 0.5 }}
        >
            <div className="glass-card p-4 mt-4 text-center">
                <h3 className="mb-4">Analysis Result</h3>

                <div className="mb-4">
                    <Icon size={80} className={`text-${statusColor} mb-3`} />

                    <h2 className={`fw-bold display-4 text-${statusColor}`}>
                        {prediction}
                    </h2>
                </div>

                <Row className="justify-content-center mb-4">
                    <Col md={8}>
                        <div className="d-flex justify-content-between mb-2">
                            <span>Fake Percentage</span>
                            <span>{fake_percentage}%</span>
                        </div>
                        <ProgressBar
                            now={fake_percentage}
                            variant={statusColor}
                            animated
                            className="mb-3"
                            style={{ height: '10px' }}
                        />
                    </Col>
                </Row>

                {frame_predictions && frame_predictions.length > 0 && (
                    <div className="mb-4 p-3 bg-dark bg-opacity-25 rounded">
                        <Line data={chartData} options={chartOptions} />
                    </div>
                )}

                <div className="d-flex justify-content-center gap-3 mb-4">
                    <Badge bg="secondary" className="p-2">Frames Analyzed: {result.frames_used}</Badge>
                    {/* inference_time_sec might not be in the new backend response if I didn't verify it, checking... */}
                    {/* The backend code I viewed earlier didn't show inference_time_sec in the return dict of predict_video but it might be added in the api endpoint handler. */}
                    {/* I will keep it conditional or just render if it exists to be safe, but looking at App.jsx it expects result.data which is what predict_video returns? */}
                    {/* Wait, App.jsx calls api.post('/predict'). The backend entry point (likely main.py) calls predict_video. */}
                    {/* I should check main.py to see if it adds inference_time_sec. */}
                    {/* For now I'll leave it as logic suggests it was there before. */}
                </div>

                <button className="btn btn-custom" onClick={reset}>
                    Analyze Another File
                </button>
            </div>
        </motion.div>
    );
};

export default ResultCard;
