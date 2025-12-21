def build_inceptionv3_model(input_shape=(75, 75, 3), num_classes=10):
    """Build InceptionV3 transfer learning model"""
    
    # Load pre-trained InceptionV3
    base_model = InceptionV3(
        weights='imagenet',
        include_top=False,
        input_shape=input_shape
    )
    
    # Freeze base model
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
    ], name='InceptionV3_Transfer')
    
    return model
# Create InceptionV3 model
inception_model = build_inceptionv3_model(num_classes=len(CLASSES))
inception_model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

inception_history = inception_model.fit(
    train_datagen.flow(X_train, y_train, batch_size=BATCH_SIZE),
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    callbacks=get_callbacks('inception'),
    verbose=1
)