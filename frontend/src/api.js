import axios from 'axios';

const API_BASE_URL = 'http://localhost:8000';

export const predictYield = async (formData) => {
  try {
    const response = await axios.post(`${API_BASE_URL}/predict`, formData);
    return response.data;
  } catch (error) {
    if (error.response && error.response.data) {
      throw new Error(error.response.data.detail || 'Failed to predict yield');
    }
    throw new Error('Network error. Ensure the FastAPI backend is running.');
  }
};
