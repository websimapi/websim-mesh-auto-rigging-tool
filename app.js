import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFExporter } from 'three/addons/exporters/GLTFExporter.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import * as poseDetection from '@tensorflow-models/pose-detection';
import * as tf from '@tensorflow/tfjs';
import '@tensorflow/tfjs-core';
import '@tensorflow/tfjs-backend-webgl';

!function() {
    // Global variables
    let uploadedModel = null;
    let detectedPose = null;
    let modelScene, modelCamera, modelRenderer, controls;
    let poseCanvasContext;
    let humanSkeleton = null;
    let skeletonHelper = null;
    let originalModel = null;
    let uploadedImage = null;

    // DOM Elements
    const uploadArea = document.getElementById('uploadArea');
    const imageUpload = document.getElementById('imageUpload');
    const poseCanvas = document.getElementById('poseCanvas');
    const modelCanvas = document.getElementById('modelCanvas');
    const detectPoseBtn = document.getElementById('detectPoseBtn');
    const generateRigBtn = document.getElementById('generateRigBtn');
    const exportBtn = document.getElementById('exportBtn');
    const jointInfo = document.getElementById('jointInfo');
    const loading = document.getElementById('loading');

    // Initialize 3D scene
    function initModelScene() {
        // Create scene
        modelScene = new THREE.Scene();
        modelScene.background = new THREE.Color(0xf9fafb);
        
        // Add lights
        const ambientLight = new THREE.AmbientLight(0xffffff, 0.5);
        modelScene.add(ambientLight);
        
        const directionalLight = new THREE.DirectionalLight(0xffffff, 1);
        directionalLight.position.set(1, 1, 1);
        modelScene.add(directionalLight);
        
        // Create camera
        modelCamera = new THREE.PerspectiveCamera(45, modelCanvas.clientWidth / modelCanvas.clientHeight, 0.1, 1000);
        modelCamera.position.set(0, 1, 3);
        
        // Create renderer
        modelRenderer = new THREE.WebGLRenderer({ canvas: modelCanvas, antialias: true });
        modelRenderer.setSize(modelCanvas.clientWidth, modelCanvas.clientHeight);
        
        // Add orbit controls
        controls = new OrbitControls(modelCamera, modelRenderer.domElement);
        controls.enableDamping = true;
        
        // Start rendering loop
        animate();
    }

    // Handle model upload
    function handleModelUpload(file) {
        const reader = new FileReader();
        
        reader.onload = (e) => {
            const loader = new GLTFLoader();
            
            loader.parse(e.target.result, '', (gltf) => {
                uploadedModel = gltf.scene;
                originalModel = gltf.scene.clone();
                
                // Clear existing scene
                while(modelScene.children.length > 0) { 
                    modelScene.remove(modelScene.children[0]); 
                }
                
                // Add model to scene
                modelScene.add(uploadedModel);
                
                // Center and scale model
                const box = new THREE.Box3().setFromObject(uploadedModel);
                const center = box.getCenter(new THREE.Vector3());
                const size = box.getSize(new THREE.Vector3());
                
                uploadedModel.position.x = -center.x;
                uploadedModel.position.y = -center.y + size.y/2;
                uploadedModel.position.z = -center.z;
                
                const scale = 1 / Math.max(size.x, size.y, size.z);
                uploadedModel.scale.set(scale, scale, scale);
                
                // Take screenshot of the model for pose detection
                captureModelImage();
                
                // Enable pose detection button
                detectPoseBtn.disabled = false;
            }, (error) => {
                console.error('Error loading model:', error);
                alert('Error loading model. Please try a different file.');
            });
        };
        
        reader.readAsArrayBuffer(file);
    }

    // Capture model image for pose detection
    function captureModelImage() {
        // Reset camera for front view
        modelCamera.position.set(0, 1, 3);
        modelCamera.lookAt(0, 1, 0);
        controls.update();
        
        // Render the scene
        modelRenderer.render(modelScene, modelCamera);
        
        // Capture the canvas image
        modelCanvas.toBlob((blob) => {
            const url = URL.createObjectURL(blob);
            uploadedImage = new Image();
            uploadedImage.onload = () => {
                // Create temporary canvas for pose detection
                poseCanvas.width = uploadedImage.width;
                poseCanvas.height = uploadedImage.height;
                
                poseCanvasContext = poseCanvas.getContext('2d');
                poseCanvasContext.clearRect(0, 0, poseCanvas.width, poseCanvas.height);
                poseCanvasContext.drawImage(uploadedImage, 0, 0);
            };
            uploadedImage.src = url;
        });
    }

    // Upload event handlers
    uploadArea.addEventListener('click', () => {
        imageUpload.click();
    });

    uploadArea.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadArea.style.borderColor = '#4F46E5';
        uploadArea.style.backgroundColor = '#f9fafb';
    });

    uploadArea.addEventListener('dragleave', () => {
        uploadArea.style.borderColor = '#d1d5db';
        uploadArea.style.backgroundColor = '#ffffff';
    });

    uploadArea.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadArea.style.borderColor = '#d1d5db';
        uploadArea.style.backgroundColor = '#ffffff';
        
        const files = e.dataTransfer.files;
        if (files.length > 0 && (files[0].name.endsWith('.gltf') || files[0].name.endsWith('.glb'))) {
            handleModelUpload(files[0]);
        } else {
            alert('Please upload a 3D model file (GLTF or GLB format)');
        }
    });

    imageUpload.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            if (e.target.files[0].name.endsWith('.gltf') || e.target.files[0].name.endsWith('.glb')) {
                handleModelUpload(e.target.files[0]);
            } else {
                alert('Please upload a 3D model file (GLTF or GLB format)');
            }
        }
    });

    // Create a skeleton based on pose detection
    function createSkeletonFromPose(pose) {
        if (!pose || !pose.keypoints) return;
        
        // Clear previous skeleton if exists
        if (humanSkeleton) {
            modelScene.remove(humanSkeleton);
        }
        
        if (skeletonHelper) {
            modelScene.remove(skeletonHelper);
        }
        
        // Create bones structure
        const bones = [];
        
        // Create a root bone
        const rootBone = new THREE.Bone();
        rootBone.name = 'root';
        rootBone.position.set(0, 0, 0);
        bones.push(rootBone);
        
        // Map PoseNet keypoints to bone positions
        const keypoints = pose.keypoints;
        const keypointMap = {};
        
        keypoints.forEach(keypoint => {
            keypointMap[keypoint.name] = {
                x: (keypoint.x / poseCanvas.width) * 2 - 1,
                y: -((keypoint.y / poseCanvas.height) * 2 - 1),
                score: keypoint.score
            };
        });
        
        // Create hip bone
        const hipBone = new THREE.Bone();
        hipBone.name = 'hip';
        hipBone.position.set(0, 0.5, 0);
        rootBone.add(hipBone);
        bones.push(hipBone);
        
        // Create spine bone
        const spineBone = new THREE.Bone();
        spineBone.name = 'spine';
        if (keypointMap['left_hip'] && keypointMap['right_hip'] && keypointMap['left_shoulder'] && keypointMap['right_shoulder']) {
            const hipMidX = (keypointMap['left_hip'].x + keypointMap['right_hip'].x) / 2;
            const hipMidY = (keypointMap['left_hip'].y + keypointMap['right_hip'].y) / 2;
            const shoulderMidX = (keypointMap['left_shoulder'].x + keypointMap['right_shoulder'].x) / 2;
            const shoulderMidY = (keypointMap['left_shoulder'].y + keypointMap['right_shoulder'].y) / 2;
            
            spineBone.position.set(shoulderMidX - hipMidX, shoulderMidY - hipMidY, 0);
        } else {
            spineBone.position.set(0, 0.5, 0);
        }
        hipBone.add(spineBone);
        bones.push(spineBone);
        
        // Create neck bone
        const neckBone = new THREE.Bone();
        neckBone.name = 'neck';
        if (keypointMap['left_shoulder'] && keypointMap['right_shoulder'] && keypointMap['nose']) {
            const shoulderMidX = (keypointMap['left_shoulder'].x + keypointMap['right_shoulder'].x) / 2;
            const shoulderMidY = (keypointMap['left_shoulder'].y + keypointMap['right_shoulder'].y) / 2;
            neckBone.position.set(keypointMap['nose'].x - shoulderMidX, keypointMap['nose'].y - shoulderMidY, 0);
        } else {
            neckBone.position.set(0, 0.2, 0);
        }
        spineBone.add(neckBone);
        bones.push(neckBone);
        
        // Create left arm bones
        if (keypointMap['left_shoulder'] && keypointMap['left_elbow'] && keypointMap['left_wrist']) {
            const leftShoulderBone = new THREE.Bone();
            leftShoulderBone.name = 'leftShoulder';
            leftShoulderBone.position.set(
                keypointMap['left_shoulder'].x - keypointMap['right_shoulder'].x, 
                keypointMap['left_shoulder'].y - keypointMap['right_shoulder'].y, 
                0
            );
            spineBone.add(leftShoulderBone);
            bones.push(leftShoulderBone);
            
            const leftElbowBone = new THREE.Bone();
            leftElbowBone.name = 'leftElbow';
            leftElbowBone.position.set(
                keypointMap['left_elbow'].x - keypointMap['left_shoulder'].x, 
                keypointMap['left_elbow'].y - keypointMap['left_shoulder'].y, 
                0
            );
            leftShoulderBone.add(leftElbowBone);
            bones.push(leftElbowBone);
            
            const leftWristBone = new THREE.Bone();
            leftWristBone.name = 'leftWrist';
            leftWristBone.position.set(
                keypointMap['left_wrist'].x - keypointMap['left_elbow'].x, 
                keypointMap['left_wrist'].y - keypointMap['left_elbow'].y, 
                0
            );
            leftElbowBone.add(leftWristBone);
            bones.push(leftWristBone);
        }
        
        // Create right arm bones
        if (keypointMap['right_shoulder'] && keypointMap['right_elbow'] && keypointMap['right_wrist']) {
            const rightShoulderBone = new THREE.Bone();
            rightShoulderBone.name = 'rightShoulder';
            rightShoulderBone.position.set(
                keypointMap['right_shoulder'].x - keypointMap['left_shoulder'].x, 
                keypointMap['right_shoulder'].y - keypointMap['left_shoulder'].y, 
                0
            );
            spineBone.add(rightShoulderBone);
            bones.push(rightShoulderBone);
            
            const rightElbowBone = new THREE.Bone();
            rightElbowBone.name = 'rightElbow';
            rightElbowBone.position.set(
                keypointMap['right_elbow'].x - keypointMap['right_shoulder'].x, 
                keypointMap['right_elbow'].y - keypointMap['right_shoulder'].y, 
                0
            );
            rightShoulderBone.add(rightElbowBone);
            bones.push(rightElbowBone);
            
            const rightWristBone = new THREE.Bone();
            rightWristBone.name = 'rightWrist';
            rightWristBone.position.set(
                keypointMap['right_wrist'].x - keypointMap['right_elbow'].x, 
                keypointMap['right_wrist'].y - keypointMap['right_elbow'].y, 
                0
            );
            rightElbowBone.add(rightWristBone);
            bones.push(rightWristBone);
        }
        
        // Create left leg bones
        if (keypointMap['left_hip'] && keypointMap['left_knee'] && keypointMap['left_ankle']) {
            const leftHipBone = new THREE.Bone();
            leftHipBone.name = 'leftHip';
            leftHipBone.position.set(
                keypointMap['left_hip'].x - keypointMap['right_hip'].x, 
                keypointMap['left_hip'].y - keypointMap['right_hip'].y, 
                0
            );
            hipBone.add(leftHipBone);
            bones.push(leftHipBone);
            
            const leftKneeBone = new THREE.Bone();
            leftKneeBone.name = 'leftKnee';
            leftKneeBone.position.set(
                keypointMap['left_knee'].x - keypointMap['left_hip'].x, 
                keypointMap['left_knee'].y - keypointMap['left_hip'].y, 
                0
            );
            leftHipBone.add(leftKneeBone);
            bones.push(leftKneeBone);
            
            const leftAnkleBone = new THREE.Bone();
            leftAnkleBone.name = 'leftAnkle';
            leftAnkleBone.position.set(
                keypointMap['left_ankle'].x - keypointMap['left_knee'].x, 
                keypointMap['left_ankle'].y - keypointMap['left_knee'].y, 
                0
            );
            leftKneeBone.add(leftAnkleBone);
            bones.push(leftAnkleBone);
        }
        
        // Create right leg bones
        if (keypointMap['right_hip'] && keypointMap['right_knee'] && keypointMap['right_ankle']) {
            const rightHipBone = new THREE.Bone();
            rightHipBone.name = 'rightHip';
            rightHipBone.position.set(
                keypointMap['right_hip'].x - keypointMap['left_hip'].x, 
                keypointMap['right_hip'].y - keypointMap['left_hip'].y, 
                0
            );
            hipBone.add(rightHipBone);
            bones.push(rightHipBone);
            
            const rightKneeBone = new THREE.Bone();
            rightKneeBone.name = 'rightKnee';
            rightKneeBone.position.set(
                keypointMap['right_knee'].x - keypointMap['right_hip'].x, 
                keypointMap['right_knee'].y - keypointMap['right_hip'].y, 
                0
            );
            rightHipBone.add(rightKneeBone);
            bones.push(rightKneeBone);
            
            const rightAnkleBone = new THREE.Bone();
            rightAnkleBone.name = 'rightAnkle';
            rightAnkleBone.position.set(
                keypointMap['right_ankle'].x - keypointMap['right_knee'].x, 
                keypointMap['right_ankle'].y - keypointMap['right_knee'].y, 
                0
            );
            rightKneeBone.add(rightAnkleBone);
            bones.push(rightAnkleBone);
        }
        
        // Create skeleton
        humanSkeleton = new THREE.Skeleton(bones);
        modelScene.add(rootBone);
        
        // Create a skeleton helper for visualization
        skeletonHelper = new THREE.SkeletonHelper(rootBone);
        skeletonHelper.material.linewidth = 2;
        modelScene.add(skeletonHelper);
        
        // Apply skeleton to the uploaded model
        applySkeletonToMesh(humanSkeleton);
    }

    // Apply skeleton to the uploaded model
    function applySkeletonToMesh(skeleton) {
        if (!uploadedModel) return;
        
        // Create a clone of the original model to apply the skeleton
        const riggedModel = null; // Assume SkeletonUtils.clone is not used
        
        // Attempt to find meshes to apply skinning
        uploadedModel.traverse((node) => {
            if (node.isMesh) {
                // Create new skinned mesh
                const geometry = node.geometry.clone();
                const material = new THREE.MeshStandardMaterial({ 
                    color: node.material.color || 0x4F46E5,
                    wireframe: false,
                    skinning: true
                });
                
                // Set up bone indices and weights (simplified for demo)
                const skinIndices = [];
                const skinWeights = [];
                
                for (let i = 0; i < geometry.attributes.position.count; i++) {
                    // Simple weighting strategy based on y position
                    const y = geometry.attributes.position.array[i * 3 + 1];
                    
                    if (y > 0.5) {
                        // Upper body
                        skinIndices.push(2, 0, 0, 0);
                        skinWeights.push(1, 0, 0, 0);
                    } else {
                        // Lower body
                        skinIndices.push(1, 0, 0, 0);
                        skinWeights.push(1, 0, 0, 0);
                    }
                }
                
                geometry.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(skinIndices, 4));
                geometry.setAttribute('skinWeight', new THREE.Float32BufferAttribute(skinWeights, 4));
                
                const skinnedMesh = new THREE.SkinnedMesh(geometry, material);
                skinnedMesh.add(skeleton.bones[0]); // Add root bone
                skinnedMesh.bind(skeleton);
                
                // Replace the original mesh with skinned mesh
                node.parent.add(skinnedMesh);
                node.parent.remove(node);
            }
        });
        
        // Remove original model and add rigged model
        modelScene.remove(uploadedModel);
        modelScene.add(uploadedModel);
        
        // Store rigged model for export
        uploadedModel = uploadedModel;
    }

    // Animation loop
    function animate() {
        requestAnimationFrame(animate);
        
        controls.update();
        
        // Render the scene
        modelRenderer.render(modelScene, modelCamera);
    }

    // Detect pose
    async function detectPose() {
        if (!uploadedImage) {
            alert('No model image available. Please upload a 3D model first.');
            return;
        }
        
        loading.classList.remove('hidden');
        
        try {
            // Load TensorFlow backend
            await tf.ready();
            
            // Load the MoveNet model
            const detector = await poseDetection.createDetector(
                poseDetection.SupportedModels.MoveNet,
                {
                    modelType: poseDetection.movenet.modelType.THUNDER,
                    enableSmoothing: true
                }
            );
            
            // Detect pose
            const poses = await detector.estimatePoses(uploadedImage, {
                flipHorizontal: false,
                maxPoses: 1
            });
            
            loading.classList.add('hidden');
            
            if (poses && poses.length > 0) {
                detectedPose = poses[0];
                
                // Draw pose on canvas
                drawPose(detectedPose);
                
                // Display joint information
                displayJointInfo(detectedPose);
                
                // Enable generate rig button
                generateRigBtn.disabled = false;
            } else {
                alert('No pose detected. Try adjusting the camera angle or lighting.');
            }
        } catch (error) {
            loading.classList.add('hidden');
            console.error('Error detecting pose:', error);
            alert('Error during pose detection: ' + error.message);
        }
    }

    // Draw the detected pose on the canvas
    function drawPose(pose) {
        // Clear canvas
        poseCanvasContext.clearRect(0, 0, poseCanvas.width, poseCanvas.height);
        poseCanvasContext.drawImage(uploadedImage, 0, 0, poseCanvas.width, poseCanvas.height);
        
        // Draw keypoints
        pose.keypoints.forEach(keypoint => {
            if (keypoint.score > 0.3) {
                const { x, y } = keypoint;
                
                // Draw circle at keypoint
                poseCanvasContext.beginPath();
                poseCanvasContext.arc(x, y, 5, 0, 2 * Math.PI);
                poseCanvasContext.fillStyle = '#4F46E5';
                poseCanvasContext.fill();
                
                // Add label
                poseCanvasContext.fillStyle = 'white';
                poseCanvasContext.strokeStyle = 'black';
                poseCanvasContext.lineWidth = 2;
                poseCanvasContext.font = '12px Arial';
                poseCanvasContext.strokeText(keypoint.name, x + 8, y);
                poseCanvasContext.fillText(keypoint.name, x + 8, y);
            }
        });
        
        // Draw skeleton
        const connections = [
            ['nose', 'left_eye'], ['nose', 'right_eye'],
            ['left_eye', 'left_ear'], ['right_eye', 'right_ear'],
            ['nose', 'left_shoulder'], ['nose', 'right_shoulder'],
            ['left_shoulder', 'left_elbow'], ['right_shoulder', 'right_elbow'],
            ['left_elbow', 'left_wrist'], ['right_elbow', 'right_wrist'],
            ['left_shoulder', 'right_shoulder'],
            ['left_shoulder', 'left_hip'], ['right_shoulder', 'right_hip'],
            ['left_hip', 'right_hip'],
            ['left_hip', 'left_knee'], ['right_hip', 'right_knee'],
            ['left_knee', 'left_ankle'], ['right_knee', 'right_ankle']
        ];
        
        // Create keypoint map for easier lookup
        const keypointMap = {};
        pose.keypoints.forEach(keypoint => {
            keypointMap[keypoint.name] = keypoint;
        });
        
        poseCanvasContext.strokeStyle = '#4F46E5';
        poseCanvasContext.lineWidth = 2;
        
        connections.forEach(([from, to]) => {
            const fromPoint = keypointMap[from];
            const toPoint = keypointMap[to];
            
            if (fromPoint && toPoint && fromPoint.score > 0.3 && toPoint.score > 0.3) {
                poseCanvasContext.beginPath();
                poseCanvasContext.moveTo(fromPoint.x, fromPoint.y);
                poseCanvasContext.lineTo(toPoint.x, toPoint.y);
                poseCanvasContext.stroke();
            }
        });
    }

    // Display joint information
    function displayJointInfo(pose) {
        jointInfo.innerHTML = '';
        
        pose.keypoints.forEach(keypoint => {
            if (keypoint.score > 0.3) {
                const jointItem = document.createElement('div');
                jointItem.className = 'joint-item';
                jointItem.textContent = `${keypoint.name}: (${Math.round(keypoint.x)}, ${Math.round(keypoint.y)}) Score: ${keypoint.score.toFixed(2)}`;
                jointInfo.appendChild(jointItem);
            }
        });
    }

    // Generate 3D rig from pose
    function generateRig() {
        if (!detectedPose) return;
        
        // Create skeleton based on detected pose
        createSkeletonFromPose(detectedPose);
        
        // Enable export button
        exportBtn.disabled = false;
    }

    // Export rigged model
    function exportModel() {
        const riggedMesh = modelScene.getObjectByName("riggedMesh");
        
        if (!riggedMesh) {
            alert('No rigged mesh available to export');
            return;
        }
        
        const exporter = new GLTFExporter();
        exporter.parse(
            riggedMesh,
            (gltf) => {
                const blob = new Blob([gltf], { type: 'application/octet-stream' });
                const link = document.createElement('a');
                link.href = URL.createObjectURL(blob);
                link.download = 'rigged_model.glb';
                link.click();
            },
            (error) => {
                console.error('Error exporting model:', error);
                alert('Error exporting model. See console for details.');
            },
            { binary: true }
        );
    }

    // Button event listeners
    detectPoseBtn.addEventListener('click', detectPose);
    generateRigBtn.addEventListener('click', generateRig);
    exportBtn.addEventListener('click', exportModel);

    // Initialize
    window.addEventListener('DOMContentLoaded', () => {
        initModelScene();
        
        // Handle window resize
        window.addEventListener('resize', () => {
            // Update 3D renderer
            if (modelRenderer && modelCamera) {
                modelCamera.aspect = modelCanvas.clientWidth / modelCanvas.clientHeight;
                modelCamera.updateProjectionMatrix();
                modelRenderer.setSize(modelCanvas.clientWidth, modelCanvas.clientHeight);
            }
        });
    });
}();