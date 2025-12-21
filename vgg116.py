def build_vgg16_model(input_shape=(75, 75, 3), num_classes=10):
    """Build VGG16 transfer learning model"""
    
    # Load pre-trained VGG16 (without top layers)
    base_model = VGG16(
        weights='imagenet',
        include_top=False,
        input_shape=input_shape
    )
    
    # Freeze base model layers
    base_model.trainable = False
    
    # Build complete model
    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.BatchNormalization(),
        layers.Dense(512, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation='softmax')
    ], name='VGG16_Transfer')
    
    return model
# Create VGG16 model
vgg16_model = build_vgg16_model(num_classes=len(CLASSES))
vgg16_model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)
print("\n" + "="*70)
print("VGG16 MODEL ARCHITECTURE")
print("="*70)

vgg16_model.summary()
vgg16_history = vgg16_model.fit(
    train_datagen.flow(X_train, y_train, batch_size=BATCH_SIZE),
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    callbacks=get_callbacks('vgg16'),
    verbose=1
)
